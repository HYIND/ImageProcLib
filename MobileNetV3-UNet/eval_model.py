"""模型层评估（语义分割指标）：在 val/test 上评估网络输出的类别图，不包含 mask→四边形后处理。

类别为 2 类（background / paper，见 config.py 的 ClassConfig）：所有文档区域都算 paper，
不再区分主文档与其他文档。模型输出 (B,C,H,W) logits，按 argmax 得到通道索引类别图。
指标（逐图计算后汇总，GT 中不含该类别的图不参与该类 Dice/IoU/P/R 的统计）：
    逐类 Dice / IoU / Precision / Recall（mean / median / std / P5 / P95）
    前景类宏平均 + 按 EvalConfig.score_weights 加权的 weighted_* 指标 + IoU>0.9 成功率
    （二类时前景只有 paper，weighted_* 与宏平均等价）
    场景拆分：single_doc（GT 原始 mask 只有 1 个实例） / multi_doc（>=2 个实例），各输出全部类别指标
    按 GT paper 占图面积分桶：<10% / 10–50% / >50%
    误检统计：GT 不含某类的图上，该类被预测出来的图片比例与误检面积占比
    像素级混淆矩阵：行=GT，列=预测
    per_image.csv：每类 dice/iou/precision/recall/gt_area/pred_area/fp/fn，以及宏平均/加权分/场景
    predict/<同名图片>.png：四宫格可视化（原图 / GT mask / 预测 mask / 误差图）
    low_precision/<同名图片>.png：paper IoU < low_paper_iou_threshold 的低准确性样本
    low_precision.json：低准确性汇总

配置优先级：命令行参数 > config.py 的 EVAL_CONFIG。

用法（项目根目录）：
    python eval_model.py                          # 默认 split=all：依次评估 val 和 test
    python eval_model.py --split val              # 只评 val
    python eval_model.py --split test             # 只评 test
    python eval_model.py --ckpt checkpoints_2class/best.pt
    python eval_model.py --score-weights '{"paper":1.0}'

输出目录：
    统一为 eval/eval_<时间戳>/<split>/（split 为 val / test）
    split=all 时下面同时有 val/ 和 test/，根目录另有 summary.json 汇总
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from config import EVAL_CONFIG, ClassConfig, EvalConfig
from eval_common import (
    AREA_BUCKETS,
    METRIC_NAMES,
    ROOT,
    batch_class_stats,
    bucket_of,
    build_config,
    build_palette,
    confusion_counts,
    load_model_for_eval,
    parse_json_dict,
    render_quad,
    resolve_device,
    save_visual,
    summarize,
    validate_score_weights,
    weighted_metrics,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="多类模型层（分割指标）评估，默认值来自 config.py 的 EVAL_CONFIG")

    g = ap.add_argument_group("评估配置覆盖（不传则用 config.py 的 EVAL_CONFIG）")
    g.add_argument("--ckpt", type=str, default=None, help="要评估的存档 .pt")
    g.add_argument("--split", type=str, default=None, help="val / test / all（默认 all：依次评估 val 和 test）")
    g.add_argument("--manifest", type=str, default=None)
    g.add_argument("--image-size", type=int, default=None, help="不传则沿用存档 config 里的 image_size")
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--num-workers", type=int, default=None)
    g.add_argument("--device", type=str, default=None, help="auto / cuda / cpu")
    g.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    g.add_argument("--output-dir", type=str, default=None, help="产物目录（默认 eval/）")
    g.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=None,
                   help="是否输出四宫格可视化（predict/ 与 low_precision/）")
    g.add_argument("--low-paper-iou-threshold", type=float, default=None,
                   help="paper IoU 低于此值判为低准确性（默认 0.7）")
    g.add_argument("--high-fp-area-frac", type=float, default=None,
                   help="GT 不含某类的图上误检面积占比 >= 此值记入 false_positive high_fp（默认 0.01）")
    g.add_argument("--score-weights", type=parse_json_dict, default=None,
                   help='加权分权重 JSON，例如 \'{"paper":1.0}\'')
    return ap.parse_args()


def _class_summary(rows: list[dict], names: list[str]) -> dict:
    out = {}
    for name in names:
        vals = [r["classes"][name] for r in rows if name in r["classes"]]
        out[name] = {
            m: summarize(np.asarray([v[m] for v in vals], dtype=np.float64))
            for m in METRIC_NAMES
        }
    return out


def _subset_summary(
    rows: list[dict],
    names: list[str],
    low_fn,
) -> dict:
    """对一组图片计算逐类指标、宏平均、加权分、低准确性比例和成功率。"""
    per_class = _class_summary(rows, names)
    macro = {
        m: np.asarray([r["macro"][m] for r in rows], dtype=np.float64) for m in METRIC_NAMES
    }
    weighted = {
        m: np.asarray([r["weighted"][m] for r in rows], dtype=np.float64) for m in METRIC_NAMES
    }
    has_macro = ~np.isnan(macro["iou"])
    has_weighted = ~np.isnan(weighted["iou"])
    low_rows = [r for r in rows if low_fn(r)]
    return {
        "n_images": len(rows),
        "n_low": len(low_rows),
        "low_ratio": (len(low_rows) / len(rows)) if rows else float("nan"),
        "per_class": per_class,
        "macro": {m: summarize(macro[m][has_macro]) for m in METRIC_NAMES},
        "weighted": {m: summarize(weighted[m][has_weighted]) for m in METRIC_NAMES},
        "success_rate_macro_iou_gt_0.9": (
            float((macro["iou"][has_macro] > 0.9).mean()) if has_macro.any() else float("nan")
        ),
        "success_rate_weighted_iou_gt_0.9": (
            float((weighted["iou"][has_weighted] > 0.9).mean()) if has_weighted.any() else float("nan")
        ),
    }


def _row_brief(r: dict, total_px: int, cfg: EvalConfig, paper_name: str) -> dict:
    """写入 low_precision.json 的单图明细。"""
    tags: list[str] = []
    m = r["classes"].get(paper_name)
    if m is not None:
        if m["iou"] < cfg.low_paper_iou_threshold:
            tags.append("paper_low_iou")
        if m["recall"] < 0.7:
            tags.append("paper_low_recall")
        if m["precision"] < 0.7:
            tags.append("paper_low_precision")
    if r["area_frac"] < 0.10:
        tags.append("small_doc")
    return {
        "image": r["image"],
        "file": r["file"],
        "area_frac": r["area_frac"],
        "bucket": r["bucket"],
        "scene": r["scene"],
        "paper_iou": r["paper_iou"],
        "macro": r["macro"],
        "weighted": r["weighted"],
        "classes": r["classes"],
        "tags": tags,
    }


def evaluate_split(
    split: str,
    cfg: EvalConfig,
    model: torch.nn.Module,
    classes: ClassConfig,
    device: torch.device,
    use_amp: bool,
    ckpt_path: Path,
    ckpt_meta: dict,
    manifest: Path,
    image_size: int,
    out_dir: Path,
    palette: np.ndarray,
) -> dict:
    """在单个 split（val 或 test）上评估，写出该 split 的全部产物，返回精简汇总。"""
    from datasets.rwmd import build_dataloader, load_manifest

    num_classes = classes.num_classes
    names = list(classes.channel_names)
    fg_idx = [i for i, n in enumerate(names) if n != "background"]
    fg_names = [names[i] for i in fg_idx]
    paper_ch = classes.channel_of_name("paper") if classes.has_name("paper") else fg_idx[0]
    paper_name = names[paper_ch]
    weights = validate_score_weights(cfg.score_weights, classes)
    total_px = image_size * image_size

    # 场景拆分不依赖类别图（二类下所有纸都是 paper），直接看原始实例标号图有几个非零实例
    items = load_manifest(manifest)
    mask_by_image = {it["image"]: it["mask"] for it in items}
    scene_cache: dict[str, str] = {}

    def scene_of(image_rel: str) -> str:
        if image_rel not in scene_cache:
            raw = np.array(Image.open(ROOT / mask_by_image[image_rel]))
            vals = np.unique(raw)
            vals = vals[vals > 0]
            scene_cache[image_rel] = "multi_doc" if vals.size > 1 else "single_doc"
        return scene_cache[image_rel]

    loader = build_dataloader(
        split=split,
        batch_size=cfg.batch_size,
        image_size=image_size,
        manifest=manifest,
        shuffle=False,
        num_workers=cfg.num_workers,
        persistent_workers=False,
        classes=classes,
    )
    print(
        f"\n[{split}] dataset    : n={len(loader.dataset)}  image_size={image_size}  "
        f"device={device}  amp={use_amp}  workers={cfg.num_workers}"
    )
    print(f"[{split}] classes    : {classes.classes}  channel_names={names}")
    print(f"[{split}] score_w    : {weights}")

    out_dir.mkdir(parents=True, exist_ok=True)
    predict_dir = out_dir / "predict"
    low_dir = out_dir / "low_precision"
    if cfg.visualize:
        predict_dir.mkdir(parents=True, exist_ok=True)
        low_dir.mkdir(parents=True, exist_ok=True)

    def is_low_paper(r: dict) -> bool:
        v = r["classes"].get(paper_name)
        return v is not None and v["iou"] < cfg.low_paper_iou_threshold

    rows: list[dict] = []
    conf_total = torch.zeros(num_classes * num_classes, dtype=torch.long)
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"eval {split}", leave=False, dynamic_ncols=True):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)      # (B,S,S) long
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(x)
            pred = logits.float().argmax(dim=1)                  # (B,S,S)
            bs = pred.size(0)

            stats = batch_class_stats(pred, y, names)
            conf_total += confusion_counts(pred, y, num_classes)
            paper_area = (y == paper_ch).flatten(1).float().mean(dim=1).cpu()
            if cfg.visualize:
                pred_np_all = pred.detach().cpu().numpy()
                gt_np_all = batch["mask"].numpy()

            for i in range(bs):
                path_str = str(batch["path"][i])
                fname = Path(path_str).name
                stats_all = {}
                for name in names:
                    st = stats[name]
                    rec = {k: float(st[k][i].item()) for k in
                           ("dice", "iou", "precision", "recall", "gt_area", "pred_area", "fp", "fn")}
                    rec["present"] = bool(st["present"][i].item())
                    stats_all[name] = rec
                present_classes = {
                    name: {m: stats_all[name][m] for m in METRIC_NAMES}
                    for name in names if stats_all[name]["present"]
                }
                present_fg = [n for n in fg_names if n in present_classes]
                row = {
                    "image": path_str,
                    "file": fname,
                    "area_frac": float(paper_area[i].item()),
                    "bucket": bucket_of(float(paper_area[i].item())),
                    "scene": scene_of(path_str),
                    "classes": present_classes,
                    "stats_all": stats_all,
                    "macro": {
                        m: (sum(present_classes[n][m] for n in present_fg) / len(present_fg))
                        if present_fg else float("nan")
                        for m in METRIC_NAMES
                    },
                    "weighted": weighted_metrics(present_classes, fg_names, weights),
                }
                row["paper_iou"] = row["classes"].get(paper_name, {}).get("iou", float("nan"))
                rows.append(row)

                if cfg.visualize:
                    canvas = render_quad(
                        batch["image"][i], gt_np_all[i], pred_np_all[i], palette,
                        macro_iou=row["macro"]["iou"],
                    )
                    pred_path = predict_dir / fname
                    save_visual(canvas, pred_path)
                    if is_low_paper(row):
                        shutil.copyfile(pred_path, low_dir / fname)

    # 逐类汇总
    per_class = _class_summary(rows, names)

    # 场景 / 总体汇总
    all_summary = _subset_summary(rows, names, is_low_paper)
    subsets = {
        "all": all_summary,
        "single_doc": _subset_summary(
            [r for r in rows if r["scene"] == "single_doc"], names, is_low_paper
        ),
        "multi_doc": _subset_summary(
            [r for r in rows if r["scene"] == "multi_doc"], names, is_low_paper
        ),
    }
    scene_counts = {
        "single_doc": int(sum(1 for r in rows if r["scene"] == "single_doc")),
        "multi_doc": int(sum(1 for r in rows if r["scene"] == "multi_doc")),
    }

    overall = {
        "dice": all_summary["macro"]["dice"],
        "iou": all_summary["macro"]["iou"],
        "precision": all_summary["macro"]["precision"],
        "recall": all_summary["macro"]["recall"],
        "success_rate_iou_gt_0.9": all_summary["success_rate_macro_iou_gt_0.9"],
        "weighted": all_summary["weighted"],
        "success_rate_weighted_iou_gt_0.9": all_summary["success_rate_weighted_iou_gt_0.9"],
    }

    # 面积分桶
    area_valid = np.asarray([r["area_frac"] for r in rows], dtype=np.float64)
    buckets = {}
    for name, lo, hi in AREA_BUCKETS:
        mask = (area_valid >= lo) & (area_valid < hi)
        sub = [r for r, ok in zip(rows, mask) if ok]
        b = _subset_summary(sub, names, is_low_paper)
        b["count"] = b["n_images"]
        b["dice"] = b["macro"]["dice"]
        b["iou"] = b["macro"]["iou"]
        buckets[name] = b

    # 误检统计：GT 不含该类的图里，该类被预测出来的情况
    false_positive = {}
    for name in names:
        absent = [r for r in rows if not r["stats_all"][name]["present"]]
        if absent:
            fp_frac = np.asarray(
                [r["stats_all"][name]["fp"] / total_px for r in absent], dtype=np.float64
            )
            any_fp = fp_frac > 0
            high_fp = fp_frac >= cfg.high_fp_area_frac
            false_positive[name] = {
                "n_gt_absent": len(absent),
                "n_with_any_fp": int(any_fp.sum()),
                "image_fp_rate_any": float(any_fp.mean()),
                "n_with_high_fp": int(high_fp.sum()),
                "high_fp_image_rate": float(high_fp.mean()),
                "high_fp_area_frac_threshold": cfg.high_fp_area_frac,
                "fp_area_frac_all_absent": summarize(fp_frac),
                "fp_area_frac_when_any_fp": summarize(fp_frac[any_fp]),
            }
        else:
            false_positive[name] = {
                "n_gt_absent": 0,
                "n_with_any_fp": 0,
                "image_fp_rate_any": float("nan"),
                "n_with_high_fp": 0,
                "high_fp_image_rate": float("nan"),
                "high_fp_area_frac_threshold": cfg.high_fp_area_frac,
                "fp_area_frac_all_absent": summarize(np.asarray([], dtype=np.float64)),
                "fp_area_frac_when_any_fp": summarize(np.asarray([], dtype=np.float64)),
            }

    # 像素级混淆矩阵
    mat = conf_total.reshape(num_classes, num_classes).numpy()
    row_sums = mat.sum(axis=1, keepdims=True)
    row_norm = np.divide(
        mat, row_sums, out=np.zeros_like(mat, dtype=np.float64), where=row_sums > 0
    )
    confusion = {
        "channel_names": names,
        "semantic_ids": list(classes.ids),
        "matrix_rows_gt_cols_pred": mat.tolist(),
        "row_normalized": row_norm.tolist(),
    }

    # 低准确性样本：paper IoU < low_paper_iou_threshold
    low_rows = sorted(
        [r for r in rows if is_low_paper(r)],
        key=lambda r: r["paper_iou"],
    )
    low_sub = _subset_summary(low_rows, names, is_low_paper)

    low_summary = {
        "ckpt": str(ckpt_path),
        "ckpt_stage": ckpt_meta.get("stage"),
        "ckpt_epoch": ckpt_meta.get("epoch"),
        "split": split,
        "criterion": {
            "metric": f"{paper_name} IoU",
            "operator": "<",
            "threshold": cfg.low_paper_iou_threshold,
        },
        "n_total": len(rows),
        "n_low": len(low_rows),
        "ratio": (len(low_rows) / len(rows)) if rows else float("nan"),
        "overall_low": low_sub["macro"],
        "per_class_low": low_sub["per_class"],
        "images": [_row_brief(r, total_px, cfg, paper_name) for r in low_rows],
    }

    # ---- 终端打印 ----
    print(f"\n[{split}] 模型层指标  (n={len(rows)}, channel_names={names})")
    print("按类别 (只在 GT 含该类的图上统计):")
    print(
        f"  {'class':12s} {'n':>4s} {'dice_mean':>9s} {'dice_med':>8s} {'dice_std':>8s} "
        f"{'iou_mean':>9s} {'P_mean':>7s} {'R_mean':>7s}"
    )
    for name in names:
        d = per_class[name]["dice"]
        i = per_class[name]["iou"]
        p = per_class[name]["precision"]
        r = per_class[name]["recall"]
        print(
            f"  {name:12s} {d['n']:4d} {d['mean']:9.4f} {d['median']:8.4f} {d['std']:8.4f} "
            f"{i['mean']:9.4f} {p['mean']:7.4f} {r['mean']:7.4f}"
        )
    print(f"\n前景类宏平均 (每图对存在的前景类等权平均, classes={fg_names}):")
    for m in METRIC_NAMES:
        s = overall[m]
        print(
            f"  {m:10s} mean={s['mean']:.4f}  median={s['median']:.4f}  std={s['std']:.4f}  "
            f"P5={s['p5']:.4f}  P95={s['p95']:.4f}"
        )
    print(f"  success_rate(IoU>0.9) = {overall['success_rate_iou_gt_0.9']:.4f}")
    print(f"\n按 score_weights={weights} 加权:")
    for m in ("dice", "iou"):
        s = overall["weighted"][m]
        print(
            f"  {m:10s} mean={s['mean']:.4f}  median={s['median']:.4f}  std={s['std']:.4f}  "
            f"P5={s['p5']:.4f}  P95={s['p95']:.4f}"
        )
    print(f"  success_rate(weighted IoU>0.9) = {overall['success_rate_weighted_iou_gt_0.9']:.4f}")

    print("\n场景拆分 (每个子集都输出全部类别指标):")
    for sname in ("all", "single_doc", "multi_doc"):
        s = subsets[sname]
        parts = []
        for name in names:
            if name == "background":
                continue
            d = s["per_class"][name]["dice"]
            parts.append(f"{name}: n={d['n']} dice={d['mean']:.4f}")
        print(
            f"  {sname:10s} n={s['n_images']:4d} low={s['n_low']:3d} ({s['low_ratio']:.1%})  "
            + " | ".join(parts)
        )

    print("\n按 GT paper 面积分桶 (前景宏平均 IoU / Dice):")
    for name, _, _ in AREA_BUCKETS:
        b = buckets[name]
        print(
            f"  {name:16s} n={b['count']:4d}  iou_mean={b['iou']['mean']:.4f}  "
            f"dice_mean={b['dice']['mean']:.4f}  iou_P5={b['iou']['p5']:.4f}"
        )

    print("\n误检统计 (GT 不含该类的图):")
    for name in names:
        fp = false_positive[name]
        print(
            f"  {name:12s} n_absent={fp['n_gt_absent']:4d} any_fp_rate={fp['image_fp_rate_any']:.3f} "
            f"high_fp_rate={fp['high_fp_image_rate']:.3f} "
            f"fp_area_mean={fp['fp_area_frac_all_absent']['mean']:.5f}"
        )

    print(
        f"\n低准确性样本 (paper IoU < {cfg.low_paper_iou_threshold:.2f}): "
        f"{len(low_rows)} / {len(rows)} ({low_summary['ratio']:.1%})"
    )

    # ---- 写产物 ----
    metrics = {
        "ckpt": str(ckpt_path),
        "ckpt_stage": ckpt_meta.get("stage"),
        "ckpt_epoch": ckpt_meta.get("epoch"),
        "ckpt_val_dice": ckpt_meta.get("val_dice"),
        "split": split,
        "n_images": len(rows),
        "image_size": image_size,
        "classes": classes.classes,
        "channel_names": names,
        "score_weights": weights,
        "per_class": per_class,
        "overall": overall,
        "subsets": subsets,
        "scene_counts": scene_counts,
        "buckets": buckets,
        "false_positive": false_positive,
        "confusion_matrix": confusion,
        "low_paper_iou_threshold": cfg.low_paper_iou_threshold,
        "n_low_precision": len(low_rows),
        "visualize": cfg.visualize,
        "config": asdict(cfg),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    low_json_path = out_dir / "low_precision.json"
    low_json_path.write_text(
        json.dumps(low_summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    per_image_path = out_dir / "per_image.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = [
            "image", "area_frac", "bucket", "scene",
            "macro_dice", "macro_iou", "macro_precision", "macro_recall",
            "weighted_dice", "weighted_iou", "weighted_precision", "weighted_recall",
        ]
        for name in names:
            header += [
                f"dice_{name}", f"iou_{name}", f"precision_{name}", f"recall_{name}",
                f"gt_area_{name}", f"pred_area_{name}", f"fp_{name}", f"fn_{name}",
            ]
        w.writerow(header)
        for r in rows:
            line = [
                r["image"], f"{r['area_frac']:.6f}", r["bucket"], r["scene"],
                f"{r['macro']['dice']:.6f}", f"{r['macro']['iou']:.6f}",
                f"{r['macro']['precision']:.6f}", f"{r['macro']['recall']:.6f}",
                f"{r['weighted']['dice']:.6f}", f"{r['weighted']['iou']:.6f}",
                f"{r['weighted']['precision']:.6f}", f"{r['weighted']['recall']:.6f}",
            ]
            for name in names:
                st = r["stats_all"][name]
                if st["present"]:
                    line += [
                        f"{st['dice']:.6f}", f"{st['iou']:.6f}",
                        f"{st['precision']:.6f}", f"{st['recall']:.6f}",
                    ]
                else:
                    line += ["", "", "", ""]
                line += [
                    f"{st['gt_area']:.0f}", f"{st['pred_area']:.0f}",
                    f"{st['fp']:.0f}", f"{st['fn']:.0f}",
                ]
            w.writerow(line)

    print(f"\n[{split}] artifacts  : {out_dir}")
    print(f"  metrics  : {metrics_path}")
    print(f"  per-image: {per_image_path}")
    print(f"  low json : {low_json_path}")
    if cfg.visualize:
        print(f"  predict  : {predict_dir}  ({len(rows)} images)")
        print(f"  low vis  : {low_dir}  ({len(low_rows)} images)")

    return {
        "split": split,
        "n_images": len(rows),
        "n_low_precision": len(low_rows),
        "low_ratio": low_summary["ratio"],
        "scene_counts": scene_counts,
        "overall": {
            **{m: overall[m]["mean"] for m in METRIC_NAMES},
            "success_rate_iou_gt_0.9": overall["success_rate_iou_gt_0.9"],
            "weighted_dice": overall["weighted"]["dice"]["mean"],
            "weighted_iou": overall["weighted"]["iou"]["mean"],
            "success_rate_weighted_iou_gt_0.9": overall["success_rate_weighted_iou_gt_0.9"],
        },
        "per_class": {
            name: {
                "n": per_class[name]["dice"]["n"],
                "dice_mean": per_class[name]["dice"]["mean"],
                "iou_mean": per_class[name]["iou"]["mean"],
            }
            for name in names
        },
        "artifacts": str(out_dir),
    }


def main() -> None:
    args = parse_args()
    cfg = build_config(EVAL_CONFIG, args)

    requested = str(cfg.split).lower().strip()
    if requested == "all":
        splits = ["val", "test"]
    elif requested in ("val", "test"):
        splits = [requested]
    else:
        raise ValueError(f"split 只能是 val / test / all，收到 {cfg.split!r}")
    if requested != cfg.split:
        cfg = EvalConfig(**{**asdict(cfg), "split": requested})

    print("effective eval config:")
    for k, v in asdict(cfg).items():
        print(f"  {k:22s} = {v}")

    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp) and device.type == "cuda"
    model, classes, image_size, ckpt_meta, ckpt_path = load_model_for_eval(
        cfg.ckpt, device, cfg.image_size
    )
    validate_score_weights(cfg.score_weights, classes)

    manifest = Path(cfg.manifest)
    if not manifest.is_absolute():
        manifest = ROOT / manifest

    out_root = Path(cfg.output_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_root = out_root / f"eval_{stamp}"
    run_root.mkdir(parents=True, exist_ok=True)

    print(
        f"checkpoint : {ckpt_path}  (stage={ckpt_meta['stage']} epoch={ckpt_meta['epoch']} "
        f"val_dice={ckpt_meta['val_dice'] if ckpt_meta['val_dice'] is not None else float('nan'):.4f}, "
        f"channels={classes.num_classes})"
    )
    print(f"splits     : {splits}  image_size={image_size}  device={device}  amp={use_amp}")

    palette = build_palette(classes.num_classes)
    results: dict[str, dict] = {}
    for split in splits:
        out_dir = run_root / split
        results[split] = evaluate_split(
            split=split,
            cfg=cfg,
            model=model,
            classes=classes,
            device=device,
            use_amp=use_amp,
            ckpt_path=ckpt_path,
            ckpt_meta=ckpt_meta,
            manifest=manifest,
            image_size=image_size,
            out_dir=out_dir,
            palette=palette,
        )

    if requested == "all":
        summary = {
            "ckpt": str(ckpt_path),
            **ckpt_meta,
            "split": "all",
            "splits": splits,
            "image_size": image_size,
            "classes": classes.classes,
            "score_weights": cfg.score_weights,
            "results": results,
            "config": asdict(cfg),
        }
        summary_path = run_root / "summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        print(f"\n=== all splits summary ===")
        print(
            f"  {'split':6s} {'n':>5s} {'low':>5s} {'dice':>8s} {'iou':>8s} "
            f"{'P':>8s} {'R':>8s} {'w_dice':>8s} {'w_iou':>8s} {'succ>0.9':>9s}"
        )
        for sp in splits:
            r = results[sp]
            print(
                f"  {sp:6s} {r['n_images']:5d} {r['n_low_precision']:5d} "
                f"{r['overall']['dice']:8.4f} {r['overall']['iou']:8.4f} "
                f"{r['overall']['precision']:8.4f} {r['overall']['recall']:8.4f} "
                f"{r['overall']['weighted_dice']:8.4f} {r['overall']['weighted_iou']:8.4f} "
                f"{r['overall']['success_rate_iou_gt_0.9']:9.4f}"
            )
        print(f"\nartifacts  : {run_root}")
        print(f"  summary  : {summary_path}")
        for sp in splits:
            print(f"  {sp:8s} : {results[sp]['artifacts']}")


if __name__ == "__main__":
    main()
