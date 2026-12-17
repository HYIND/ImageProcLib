"""系统层评估（独立脚本）：模型预测 mask -> 按 C++ Scanner 逻辑做几何后处理 -> 与 GT 四边形比较。

类别为 2 类（background / paper）：模型前向 argmax 得到类别图后取 paper(前景) mask，
其中包含图像里的所有纸张；主文档由后续按 C++ 评分规则对多个候选四边形排序选出。

流程（每张图）：
    1. 模型前向 argmax 得到类别图，取 paper(前景) mask；
    2. 把 mask 还原到原图分辨率 (W,H)，用 OpenCV 做连通域/外轮廓/凸包/DP 化简；
    3. 按 C++ Scanner.cpp 的 validateQuad / orderCorners / score 规则校验、排序、评分，得到四边形；
    4. 与 manifest 里的 GT 四点 (TL,TR,BR,BL) 比较：角点误差、PCK、四边形 IoU；
    5. Oracle 对照：用 GT 主文档 mask（raw == raw.max()，即标注 quad 对应的那张纸）走同一套后处理，
       衡量几何后处理本身的上限（二类模型不直接输出“只含主文档”的 mask，所以 oracle 是理想上限）。
       场景拆分（single_doc / multi_doc）与面积分桶（GT 主文档面积）也从原始实例 mask 统计。

OpenCV 只平替基础几何算子：findContours / convexHull / approxPolyDP / contourArea /
intersectConvexConvex；validateQuad（边长/面积/内角/凸性）、orderCorners 与综合评分是
C++ 业务规则，仍在 Python 里按同样参数实现。

配置优先级：命令行参数 > config.py 的 SYSTEM_EVAL_CONFIG。

用法：
    python eval_system.py                       # 默认 split=all：依次评估 val 和 test
    python eval_system.py --split val
    python eval_system.py --ckpt checkpoints_2class/best.pt
输出目录：
    eval_system/eval_<时间戳>/<split>/{metrics.json,oracle_metrics.json,per_image.csv,
                                      low_precision.json,predict/,low_precision/}
    split=all 时根目录另有 summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm.auto import tqdm

from config import SYSTEM_EVAL_CONFIG, ClassConfig, SystemEvalConfig
from eval_common import (
    AREA_BUCKETS,
    ROOT,
    add_panel_titles,
    bucket_of,
    build_config,
    build_palette,
    denormalize_image,
    draw_polygon_pil,
    load_model_for_eval,
    mask_to_rgb,
    resolve_device,
    save_visual,
    summarize,
)

# C++ Scanner.cpp detectQuad 的综合评分权重
K_CONFIDENCE_WEIGHT = 0.45
K_QUAD_AREA_WEIGHT = 0.27
K_HULL_AREA_WEIGHT = 0.18
K_CENTER_WEIGHT = 0.10


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="系统层评估：模型 mask + 四边形后处理，默认值来自 SYSTEM_EVAL_CONFIG")

    g = ap.add_argument_group("评估配置覆盖（不传则用 config.py 的 SYSTEM_EVAL_CONFIG）")
    g.add_argument("--ckpt", type=str, default=None, help="要评估的存档 .pt")
    g.add_argument("--split", type=str, default=None, help="val / test / all")
    g.add_argument("--manifest", type=str, default=None)
    g.add_argument("--image-size", type=int, default=None, help="不传则沿用存档 config 里的 image_size")
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--num-workers", type=int, default=None)
    g.add_argument("--device", type=str, default=None, help="auto / cuda / cpu")
    g.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    g.add_argument("--output-dir", type=str, default=None, help="产物目录（默认 eval_system/）")
    g.add_argument("--visualize", action=argparse.BooleanOptionalAction, default=None)
    g.add_argument("--low-quad-iou-threshold", type=float, default=None)
    g.add_argument("--component-min-area-px", type=int, default=None)
    g.add_argument("--component-min-span-px", type=int, default=None)
    g.add_argument("--min-edge-len", type=float, default=None)
    g.add_argument("--max-edge-ratio", type=float, default=None)
    g.add_argument("--min-area-frac", type=float, default=None)
    g.add_argument("--max-area-frac", type=float, default=None)
    g.add_argument("--min-angle-deg", type=float, default=None)
    g.add_argument("--max-angle-deg", type=float, default=None)
    g.add_argument("--min-confidence", type=float, default=None)
    g.add_argument("--approx-eps-start", type=float, default=None)
    g.add_argument("--approx-eps-grow", type=float, default=None)
    g.add_argument("--approx-max-iters", type=int, default=None)
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# 几何后处理（规则与 ImageCore/src/Scanner.cpp 保持一致）
# --------------------------------------------------------------------------- #
def polygon_area(pts: np.ndarray) -> float:
    """鞋带公式，返回无符号面积。"""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        return 0.0
    x = p[:, 0]
    y = p[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def _cross3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def order_corners(quad: np.ndarray) -> np.ndarray:
    """按质心极角升序排序，再循环移位到 x+y 最小的点（TL），输出 TL,TR,BR,BL。"""
    pts = np.asarray(quad, dtype=np.float64).reshape(4, 2).copy()
    center = pts.mean(axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    tl = int(np.argmin(pts[:, 0] + pts[:, 1]))
    return np.roll(pts, -tl, axis=0)


def validate_quad(quad: np.ndarray, w: int, h: int, p: SystemEvalConfig) -> bool:
    """对应 C++ validateQuad：凸性、边长、面积占比、内角。"""
    if quad is None or len(quad) != 4:
        return False
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)

    # 1) 凸性：连续三点叉积同号且不为 0
    sign = 0
    for i in range(4):
        cr = _cross3(q[i], q[(i + 1) % 4], q[(i + 2) % 4])
        if abs(cr) < 1e-9:
            return False
        s = 1 if cr > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False

    # 2) 边长
    lens = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
    min_len, max_len = min(lens), max(lens)
    if min_len < p.min_edge_len:
        return False
    if max_len / max(min_len, 1e-9) > p.max_edge_ratio:
        return False

    # 3) 面积占整图比例
    area = polygon_area(q)
    total = float(w) * float(h)
    if area < p.min_area_frac * total or area > p.max_area_frac * total:
        return False

    # 4) 内角
    for i in range(4):
        prev = q[(i + 3) % 4]
        cur = q[i]
        nxt = q[(i + 1) % 4]
        u = prev - cur
        v = nxt - cur
        denom = float(np.linalg.norm(u) * np.linalg.norm(v))
        if denom <= 1e-12:
            return False
        cos_a = float(np.clip(np.dot(u, v) / denom, -1.0, 1.0))
        deg = math.degrees(math.acos(cos_a))
        if deg < p.min_angle_deg or deg > p.max_angle_deg:
            return False
    return True


def approx_quad_from_hull(hull: np.ndarray, p: SystemEvalConfig) -> np.ndarray | None:
    """对应 C++ approxQuad：用 OpenCV approxPolyDP 做 DP 化简，eps 从 start 起按 grow 放大直到 4 点。"""
    hull32 = np.asarray(hull, dtype=np.float32).reshape(-1, 1, 2)
    if len(hull32) < 4:
        return None
    eps = float(p.approx_eps_start)
    for _ in range(max(1, int(p.approx_max_iters))):
        approx = cv2.approxPolyDP(hull32, eps, True)
        n = len(approx)
        if n == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if n < 4:
            return None
        eps *= float(p.approx_eps_grow)
    return None


def _score_candidate(c: dict, max_quad_area: float, max_hull_area: float, w: int, h: int) -> float:
    quad_norm = c["quad_area"] / max_quad_area if max_quad_area > 0 else 0.0
    hull_norm = c["hull_area"] / max_hull_area if max_hull_area > 0 else 0.0
    cx, cy = float(c["quad"][:, 0].mean()), float(c["quad"][:, 1].mean())
    half_w, half_h = w * 0.5, h * 0.5
    nx = (cx - half_w) / half_w if half_w > 0 else 0.0
    ny = (cy - half_h) / half_h if half_h > 0 else 0.0
    dist = math.hypot(nx, ny)
    center_norm = 1.0 - min(max(dist, 0.0), 1.0)
    return (
        K_CONFIDENCE_WEIGHT * c["confidence"]
        + K_QUAD_AREA_WEIGHT * quad_norm
        + K_HULL_AREA_WEIGHT * hull_norm
        + K_CENTER_WEIGHT * center_norm
    )


def mask_to_quad(mask_u8: np.ndarray, p: SystemEvalConfig) -> dict:
    """二值 mask (H,W, uint8 0/255) -> 四边形（规则与 C++ detectQuad 对齐）。

    返回 dict:
        valid: bool
        reason: empty_mask / no_candidate / no_hull / approx_failed / validate_failed / low_confidence / ok
        quad: (4,2) float64 TL,TR,BR,BL（working 分辨率）或 None
        candidate_quad / hull: 最佳候选的四边形/凸包（可视化用，可为 None）
        confidence / score / n_candidates
    """
    h, w = mask_u8.shape[:2]
    if not np.any(mask_u8):
        return {"valid": False, "reason": "empty_mask", "quad": None, "candidate_quad": None,
                "hull": None, "confidence": 0.0, "score": 0.0, "n_candidates": 0}

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates: list[dict] = []
    saw_compact = False
    saw_hull = False
    saw_quad = False

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        x, y, bw, bh = cv2.boundingRect(cnt)
        if area < p.component_min_area_px:
            continue
        if bw < p.component_min_span_px or bh < p.component_min_span_px:
            continue
        saw_compact = True

        hull = cv2.convexHull(cnt)
        if hull is None or len(hull) < 4:
            continue
        hull_pts = hull.reshape(-1, 2).astype(np.float64)
        hull_area = float(cv2.contourArea(hull_pts.astype(np.float32)))
        if hull_area < p.component_min_area_px:
            continue
        saw_hull = True

        quad = approx_quad_from_hull(hull_pts, p)
        if quad is None:
            continue
        saw_quad = True
        if not validate_quad(quad, w, h, p):
            continue

        ordered = order_corners(quad)
        quad_area = polygon_area(ordered)
        confidence = quad_area / hull_area if hull_area > 0 else 0.0
        candidates.append({
            "quad": ordered,
            "hull": hull_pts,
            "quad_area": quad_area,
            "hull_area": hull_area,
            "confidence": confidence,
        })

    if not saw_compact:
        return {"valid": False, "reason": "no_candidate", "quad": None, "candidate_quad": None,
                "hull": None, "confidence": 0.0, "score": 0.0, "n_candidates": 0}
    if not saw_hull:
        return {"valid": False, "reason": "no_hull", "quad": None, "candidate_quad": None,
                "hull": None, "confidence": 0.0, "score": 0.0, "n_candidates": 0}
    if not saw_quad:
        return {"valid": False, "reason": "approx_failed", "quad": None, "candidate_quad": None,
                "hull": None, "confidence": 0.0, "score": 0.0, "n_candidates": 0}
    if not candidates:
        return {"valid": False, "reason": "validate_failed", "quad": None, "candidate_quad": None,
                "hull": None, "confidence": 0.0, "score": 0.0, "n_candidates": 0}

    max_quad_area = max(c["quad_area"] for c in candidates)
    max_hull_area = max(c["hull_area"] for c in candidates)
    for c in candidates:
        c["score"] = _score_candidate(c, max_quad_area, max_hull_area, w, h)

    # 与 C++ 排序一致：先 confidence > min_confidence 的优先，再 score 降序，
    # 最后按 confidence / quadArea / hullArea 降序打破平局
    candidates.sort(
        key=lambda c: (
            not (c["confidence"] > p.min_confidence),
            -c["score"],
            -c["confidence"],
            -c["quad_area"],
            -c["hull_area"],
        )
    )
    best = candidates[0]
    if not (best["confidence"] > p.min_confidence):
        return {
            "valid": False, "reason": "low_confidence", "quad": None,
            "candidate_quad": best["quad"], "hull": best["hull"],
            "confidence": float(best["confidence"]), "score": float(best["score"]),
            "n_candidates": len(candidates),
        }
    return {
        "valid": True, "reason": "ok", "quad": best["quad"], "candidate_quad": best["quad"],
        "hull": best["hull"], "confidence": float(best["confidence"]),
        "score": float(best["score"]), "n_candidates": len(candidates),
    }


# --------------------------------------------------------------------------- #
# 四边形比较指标
# --------------------------------------------------------------------------- #
def quad_iou(pred_quad: np.ndarray, gt_quad: np.ndarray) -> float:
    p = np.asarray(pred_quad, dtype=np.float32).reshape(4, 2)
    g = np.asarray(gt_quad, dtype=np.float32).reshape(4, 2)
    area_p = float(cv2.contourArea(p))
    area_g = float(cv2.contourArea(g))
    if area_p <= 0 or area_g <= 0:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(p, g)
        inter = float(inter)
    except cv2.error:
        inter = 0.0
    union = area_p + area_g - inter
    if union <= 0:
        return 0.0
    return float(max(0.0, min(1.0, inter / union)))


def match_corner_errors(pred_quad: np.ndarray, gt_quad: np.ndarray) -> np.ndarray:
    """4 个循环移位里取平均角点距离最小的顺序，返回 GT 各角对应的距离 (4,)。"""
    p = np.asarray(pred_quad, dtype=np.float64).reshape(4, 2)
    g = np.asarray(gt_quad, dtype=np.float64).reshape(4, 2)
    best_errs = None
    best_mean = float("inf")
    idx = np.arange(4)
    for shift in range(4):
        errs = np.linalg.norm(p[(idx + shift) % 4] - g, axis=1)
        m = float(errs.mean())
        if m < best_mean:
            best_mean = m
            best_errs = errs
    return best_errs


def _empty_metrics() -> dict:
    nan = float("nan")
    return {
        "quad_iou": nan, "quad_iou_all": 0.0,
        "corner_err_mean": nan, "corner_err_max": nan, "corner_err_norm_mean": nan,
    }


def evaluate_quad(pred_quad: np.ndarray | None, gt_quad: np.ndarray, w: int, h: int) -> tuple[dict, np.ndarray | None]:
    """与 GT 四边形比较，返回 (指标 dict, 角点误差数组或 None)。"""
    if pred_quad is None:
        return _empty_metrics(), None
    errs = match_corner_errors(pred_quad, gt_quad)
    diag = math.hypot(w, h)
    iou = quad_iou(pred_quad, gt_quad)
    out = {
        "quad_iou": float(iou),
        "quad_iou_all": float(iou),
        "corner_err_mean": float(errs.mean()),
        "corner_err_max": float(errs.max()),
        "corner_err_norm_mean": float(errs.mean() / diag) if diag > 0 else float("nan"),
    }
    return out, errs


# --------------------------------------------------------------------------- #
# 系统层可视化
# --------------------------------------------------------------------------- #
_GT_QUAD_COLOR = (60, 140, 255)     # 蓝：GT
_PRED_QUAD_COLOR = (0, 230, 80)     # 绿：预测
_ORACLE_QUAD_COLOR = (230, 60, 230) # 品红：oracle（GT mask 走同一后处理）
_HULL_COLOR = (255, 215, 0)         # 黄：凸包


def render_system_quad(
    image_t: torch.Tensor,
    gt_mask_cls: np.ndarray,
    pred_mask_fg: np.ndarray,
    gt_quad_s: np.ndarray | None,
    pred_quad_s: np.ndarray | None,
    hull_s: np.ndarray | None,
    palette: np.ndarray,
    fg_ch: int,
    status: str,
    quad_iou_val: float,
    corner_err: float,
    oracle_quad_s: np.ndarray | None = None,
    oracle_status: str = "",
    oracle_quad_iou: float = float("nan"),
    oracle_corner_err: float = float("nan"),
) -> Image.Image:
    """系统层四宫格：原图+GT/预测/oracle 三四边形 / GT mask / 预测 mask+hull+quad / 二值误差图+三四边形。

    颜色约定：蓝=GT 标注四边形，绿=模型链路预测四边形，品红=oracle（GT 主文档 mask 走同一套
    mask_to_quad 后处理得到的四边形），黄=预测前景凸包。
    """
    s = gt_mask_cls.shape[0]
    gap = 4
    width = max(2, s // 200)
    img_np = denormalize_image(image_t)

    # panel 1: 原图 + GT 蓝 + oracle 品红 + 预测 绿
    p1 = Image.fromarray(img_np.copy())
    if gt_quad_s is not None:
        draw_polygon_pil(p1, gt_quad_s, _GT_QUAD_COLOR, width=width)
    if oracle_quad_s is not None:
        draw_polygon_pil(p1, oracle_quad_s, _ORACLE_QUAD_COLOR, width=max(2, width - 1))
    if pred_quad_s is not None:
        draw_polygon_pil(p1, pred_quad_s, _PRED_QUAD_COLOR, width=width)

    # panel 2: GT 类别 + GT 四边形 + oracle 四边形
    p2 = Image.fromarray(mask_to_rgb(gt_mask_cls, palette))
    if gt_quad_s is not None:
        draw_polygon_pil(p2, gt_quad_s, _GT_QUAD_COLOR, width=max(1, width - 1), markers=False)
    if oracle_quad_s is not None:
        draw_polygon_pil(p2, oracle_quad_s, _ORACLE_QUAD_COLOR, width=max(1, width - 1), markers=False)

    # panel 3: 预测前景 mask + 凸包(黄) + 拟合四边形(绿) + GT(蓝) + oracle(品红)
    base3 = np.full((s, s, 3), 24, dtype=np.uint8)
    main_color = palette[fg_ch].astype(np.float32)
    mask_bool = pred_mask_fg.astype(bool)
    base3[mask_bool] = (main_color * 0.75).astype(np.uint8)
    p3 = Image.fromarray(base3)
    if hull_s is not None:
        draw_polygon_pil(p3, hull_s, _HULL_COLOR, width=max(1, width - 1), markers=False)
    if gt_quad_s is not None:
        draw_polygon_pil(p3, gt_quad_s, _GT_QUAD_COLOR, width=max(1, width - 1), markers=False)
    if oracle_quad_s is not None:
        draw_polygon_pil(p3, oracle_quad_s, _ORACLE_QUAD_COLOR, width=max(1, width - 1), markers=False)
    if pred_quad_s is not None:
        draw_polygon_pil(p3, pred_quad_s, _PRED_QUAD_COLOR, width=width)

    # panel 4: 前景二值误差图 + 三四边形
    diff = np.full((s, s, 3), 24, dtype=np.uint8)
    gt_fg_bool = gt_mask_cls == fg_ch
    dim_fg = (main_color * 0.50).astype(np.uint8)
    diff[gt_fg_bool & mask_bool] = dim_fg
    diff[gt_fg_bool & ~mask_bool] = (235, 70, 70)      # 漏检 FN 红
    diff[~gt_fg_bool & mask_bool] = (255, 220, 0)      # 误检 FP 黄
    p4 = Image.fromarray(diff)
    if gt_quad_s is not None:
        draw_polygon_pil(p4, gt_quad_s, _GT_QUAD_COLOR, width=max(1, width - 1), markers=False)
    if oracle_quad_s is not None:
        draw_polygon_pil(p4, oracle_quad_s, _ORACLE_QUAD_COLOR, width=max(1, width - 1), markers=False)
    if pred_quad_s is not None:
        draw_polygon_pil(p4, pred_quad_s, _PRED_QUAD_COLOR, width=width)

    canvas = Image.new("RGB", (2 * s + gap, 2 * s + gap), (10, 10, 10))
    positions = [(0, 0), (s + gap, 0), (0, s + gap), (s + gap, s + gap)]
    for panel, pos in zip([p1, p2, p3, p4], positions):
        canvas.paste(panel, pos)

    iou_text = "nan" if math.isnan(quad_iou_val) else f"{quad_iou_val:.3f}"
    err_text = "nan" if math.isnan(corner_err) else f"{corner_err:.1f}px"
    oiou_text = "nan" if math.isnan(oracle_quad_iou) else f"{oracle_quad_iou:.3f}"
    oerr_text = "nan" if math.isnan(oracle_corner_err) else f"{oracle_corner_err:.1f}px"
    labels = [
        "image  GT(blue) / pred(green) / oracle(magenta)",
        "GT mask + GT quad(blue) / oracle(magenta)",
        f"pred mask+hull(yellow)+quad(green)  status={status}  IoU={iou_text}  corner_err={err_text}\n"
        f"oracle(GT mask, magenta)  status={oracle_status}  IoU={oiou_text}  corner_err={oerr_text}",
        "diff paper: red=miss yellow=extra  + GT/pred/oracle quads",
    ]
    add_panel_titles(canvas, positions, labels, s)
    return canvas


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def aggregate_system(rows: list[dict], key: str, p: SystemEvalConfig) -> dict:
    """对行集合计算系统指标；key='pred' 或 'oracle'。"""
    n = len(rows)
    status_counts = Counter(r[key]["status"] for r in rows)
    valid_rows = [r for r in rows if r[key]["valid"]]
    n_valid = len(valid_rows)

    iou_valid = np.asarray([r[key]["quad_iou"] for r in valid_rows], dtype=np.float64)
    iou_all = np.asarray(
        [r[key]["quad_iou"] if r[key]["valid"] else 0.0 for r in rows], dtype=np.float64
    )
    err_mean = np.asarray([r[key]["corner_err_mean"] for r in valid_rows], dtype=np.float64)
    err_max = np.asarray([r[key]["corner_err_max"] for r in valid_rows], dtype=np.float64)
    err_norm = np.asarray([r[key]["corner_err_norm_mean"] for r in valid_rows], dtype=np.float64)

    errs_flat: list[float] = []
    errs_norm_flat: list[float] = []
    for r in valid_rows:
        e = r["_pred_errs"] if key == "pred" else r["_oracle_errs"]
        en = r["_pred_errs_norm"] if key == "pred" else r["_oracle_errs_norm"]
        if e is not None:
            errs_flat.extend(float(x) for x in e)
            errs_norm_flat.extend(float(x) for x in en)
    ea = np.asarray(errs_flat, dtype=np.float64)
    ena = np.asarray(errs_norm_flat, dtype=np.float64)

    pck_px = {
        f"<{int(k)}px": float((ea < k).mean()) if ea.size else float("nan")
        for k in p.pck_px
    }
    pck_diag = {
        f"<{k * 100:g}%diag": float((ena < k).mean()) if ena.size else float("nan")
        for k in p.pck_diag_frac
    }
    return {
        "n_images": n,
        "n_valid": n_valid,
        "valid_rate": (n_valid / n) if n else float("nan"),
        "status_counts": dict(sorted(status_counts.items())),
        "quad_iou_valid": summarize(iou_valid),
        "quad_iou_all": summarize(iou_all),
        "corner_err_mean": summarize(err_mean),
        "corner_err_max": summarize(err_max),
        "corner_err_norm_mean": summarize(err_norm),
        "pck_px": pck_px,
        "pck_diag": pck_diag,
        "success_rate_valid_and_iou_gt_0.9": (
            float((iou_all > 0.9).mean()) if n else float("nan")
        ),
        "success_rate_iou_gt_0.9_among_valid": (
            float((iou_valid > 0.9).mean()) if n_valid else float("nan")
        ),
    }


def _print_agg(tag: str, agg: dict) -> None:
    qv = agg["quad_iou_valid"]
    qa = agg["quad_iou_all"]
    ce = agg["corner_err_mean"]
    print(
        f"  {tag:6s} valid={agg['n_valid']}/{agg['n_images']} ({agg['valid_rate']:.1%})  "
        f"quad_iou(valid) mean={qv['mean']:.4f} med={qv['median']:.4f}  "
        f"quad_iou(all, invalid=0) mean={qa['mean']:.4f}  "
        f"corner_err mean={ce['mean']:.2f}px med={ce['median']:.2f}px  "
        f"success(IoU>0.9)={agg['success_rate_valid_and_iou_gt_0.9']:.3f}"
    )
    pck = " ".join(f"{k}={v:.3f}" for k, v in agg["pck_px"].items())
    pck_d = " ".join(f"{k}={v:.3f}" for k, v in agg["pck_diag"].items())
    print(f"         pck_px: {pck} | pck_diag: {pck_d}")
    if agg["status_counts"]:
        print(f"         status: {agg['status_counts']}")


def evaluate_split(
    split: str,
    cfg: SystemEvalConfig,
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
    from datasets.rwmd import build_dataloader, load_manifest

    num_classes = classes.num_classes
    names = list(classes.channel_names)
    fg_idx = [i for i, n in enumerate(names) if n != "background"]
    fg_ch = classes.channel_of_name("paper") if classes.has_name("paper") else fg_idx[0]
    fg_name = names[fg_ch]

    items = load_manifest(manifest)
    item_by_path = {it["image"]: it for it in items}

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
    print(f"[{split}] foreground : channel={fg_ch} ({fg_name})  classes={classes.classes}")

    out_dir.mkdir(parents=True, exist_ok=True)
    predict_dir = out_dir / "predict"
    low_dir = out_dir / "low_precision"
    if cfg.visualize:
        predict_dir.mkdir(parents=True, exist_ok=True)
        low_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    size_cache: dict[str, tuple[int, int]] = {}

    def image_size_of(rel_path: str) -> tuple[int, int]:
        if rel_path not in size_cache:
            with Image.open(ROOT / rel_path) as im:
                size_cache[rel_path] = im.size  # (W, H)
        return size_cache[rel_path]

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"eval_system {split}", leave=False, dynamic_ncols=True):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                logits = model(x)
            pred = logits.float().argmax(dim=1)                  # (B,S,S)
            bs = pred.size(0)
            pred_np = pred.cpu().numpy().astype(np.uint8)
            gt_np = y.cpu().numpy().astype(np.uint8)

            for i in range(bs):
                path_str = str(batch["path"][i])
                fname = Path(path_str).name
                it = item_by_path[path_str]
                gt_quad = np.asarray(it["quad"], dtype=np.float64).reshape(4, 2)
                w, h = image_size_of(path_str)

                # 模型预测的 paper 前景 mask（S×S，含所有纸张）还原到原图分辨率再做几何后处理
                pred_mask_s = (pred_np[i] == fg_ch).astype(np.uint8) * 255
                pred_mask_orig = cv2.resize(pred_mask_s, (w, h), interpolation=cv2.INTER_NEAREST)
                res = mask_to_quad(pred_mask_orig, cfg)
                pred_quad_orig = res["quad"]
                pred_eval, pred_errs = evaluate_quad(pred_quad_orig, gt_quad, w, h)
                pred_group = {
                    "status": res["reason"],
                    "valid": bool(res["valid"]),
                    "confidence": float(res["confidence"]),
                    "score": float(res["score"]),
                    "mask_area_frac": float(pred_mask_s.mean() / 255.0),
                    **pred_eval,
                }

                # 原始实例 mask：既用于 oracle（GT 主文档 mask），也用于场景/面积分桶
                raw = np.array(Image.open(ROOT / it["mask"]))
                raw_vals = np.unique(raw)
                raw_vals = raw_vals[raw_vals > 0]
                if raw.max() > 0:
                    gt_main_u8 = ((raw == raw.max()) & (raw > 0)).astype(np.uint8) * 255
                else:
                    gt_main_u8 = np.zeros(raw.shape, dtype=np.uint8)
                ores = mask_to_quad(gt_main_u8, cfg)
                oracle_quad_orig = ores["quad"]
                oracle_eval, oracle_errs = evaluate_quad(oracle_quad_orig, gt_quad, w, h)
                oracle_group = {
                    "status": ores["reason"],
                    "valid": bool(ores["valid"]),
                    "confidence": float(ores["confidence"]),
                    "score": float(ores["score"]),
                    "mask_area_frac": float(gt_main_u8.mean() / 255.0),
                    **oracle_eval,
                }

                # 面积分桶/场景沿用“主文档”口径（raw 最大编号实例），不随二类标签合并而改变
                area_frac = float(gt_main_u8.mean() / 255.0)
                scene = "multi_doc" if raw_vals.size > 1 else "single_doc"
                diag = math.hypot(w, h)

                row = {
                    "image": path_str,
                    "file": fname,
                    "width": w,
                    "height": h,
                    "area_frac": area_frac,
                    "bucket": bucket_of(area_frac),
                    "scene": scene,
                    "pred": pred_group,
                    "oracle": oracle_group,
                    "_pred_errs": pred_errs,
                    "_oracle_errs": oracle_errs,
                    "_pred_errs_norm": (pred_errs / diag) if pred_errs is not None and diag > 0 else None,
                    "_oracle_errs_norm": (oracle_errs / diag) if oracle_errs is not None and diag > 0 else None,
                }
                rows.append(row)

                if cfg.visualize:
                    gt_quad_s = gt_quad * np.array([image_size / w, image_size / h], dtype=np.float64)
                    pred_quad_s = (
                        pred_quad_orig * np.array([image_size / w, image_size / h], dtype=np.float64)
                        if pred_quad_orig is not None else None
                    )
                    candidate_s = (
                        res["candidate_quad"] * np.array([image_size / w, image_size / h], dtype=np.float64)
                        if (not res["valid"] and res.get("candidate_quad") is not None) else None
                    )
                    hull_s = (
                        res["hull"] * np.array([image_size / w, image_size / h], dtype=np.float64)
                        if res.get("hull") is not None else None
                    )
                    oracle_quad_s = (
                        oracle_quad_orig * np.array([image_size / w, image_size / h], dtype=np.float64)
                        if oracle_quad_orig is not None else None
                    )
                    oracle_candidate_s = (
                        ores["candidate_quad"] * np.array([image_size / w, image_size / h], dtype=np.float64)
                        if (not ores["valid"] and ores.get("candidate_quad") is not None) else None
                    )
                    canvas = render_system_quad(
                        batch["image"][i],
                        gt_np[i],
                        pred_np[i] == fg_ch,
                        gt_quad_s,
                        pred_quad_s if pred_quad_s is not None else candidate_s,
                        hull_s,
                        palette,
                        fg_ch,
                        res["reason"],
                        pred_group["quad_iou"],
                        pred_group["corner_err_mean"],
                        oracle_quad_s=oracle_quad_s if oracle_quad_s is not None else oracle_candidate_s,
                        oracle_status=ores["reason"],
                        oracle_quad_iou=oracle_group["quad_iou"],
                        oracle_corner_err=oracle_group["corner_err_mean"],
                    )
                    pred_path = predict_dir / fname
                    save_visual(canvas, pred_path)
                    if (not pred_group["valid"]) or pred_group["quad_iou"] < cfg.low_quad_iou_threshold:
                        shutil.copyfile(pred_path, low_dir / fname)

    pred_agg = aggregate_system(rows, "pred", cfg)
    oracle_agg = aggregate_system(rows, "oracle", cfg)

    subsets = {
        "all": pred_agg,
        "single_doc": aggregate_system([r for r in rows if r["scene"] == "single_doc"], "pred", cfg),
        "multi_doc": aggregate_system([r for r in rows if r["scene"] == "multi_doc"], "pred", cfg),
    }
    oracle_subsets = {
        "all": oracle_agg,
        "single_doc": aggregate_system([r for r in rows if r["scene"] == "single_doc"], "oracle", cfg),
        "multi_doc": aggregate_system([r for r in rows if r["scene"] == "multi_doc"], "oracle", cfg),
    }
    area_valid = np.asarray([r["area_frac"] for r in rows], dtype=np.float64)
    buckets = {}
    oracle_buckets = {}
    for bname, lo, hi in AREA_BUCKETS:
        mask = (area_valid >= lo) & (area_valid < hi)
        sub = [r for r, ok in zip(rows, mask) if ok]
        buckets[bname] = aggregate_system(sub, "pred", cfg)
        oracle_buckets[bname] = aggregate_system(sub, "oracle", cfg)

    def is_low(r: dict) -> bool:
        return (not r["pred"]["valid"]) or r["pred"]["quad_iou"] < cfg.low_quad_iou_threshold

    low_rows = sorted(
        [r for r in rows if is_low(r)],
        key=lambda r: (1 if r["pred"]["valid"] else 0, r["pred"]["quad_iou_all"]),
    )

    low_summary = {
        "ckpt": str(ckpt_path),
        "ckpt_stage": ckpt_meta.get("stage"),
        "ckpt_epoch": ckpt_meta.get("epoch"),
        "split": split,
        "criterion": {
            "metric": "quadrilateral IoU (invalid detection treated as failure)",
            "operator": "<",
            "threshold": cfg.low_quad_iou_threshold,
        },
        "n_total": len(rows),
        "n_low": len(low_rows),
        "ratio": (len(low_rows) / len(rows)) if rows else float("nan"),
        "status_counts": pred_agg["status_counts"],
        "images": [
            {
                "image": r["image"],
                "file": r["file"],
                "area_frac": r["area_frac"],
                "bucket": r["bucket"],
                "scene": r["scene"],
                "status": r["pred"]["status"],
                "valid": r["pred"]["valid"],
                "quad_iou": r["pred"]["quad_iou"],
                "quad_iou_all": r["pred"]["quad_iou_all"],
                "corner_err_mean": r["pred"]["corner_err_mean"],
                "corner_err_max": r["pred"]["corner_err_max"],
                "confidence": r["pred"]["confidence"],
                "mask_area_frac": r["pred"]["mask_area_frac"],
                "oracle_status": r["oracle"]["status"],
                "oracle_valid": r["oracle"]["valid"],
                "oracle_quad_iou": r["oracle"]["quad_iou"],
                "oracle_corner_err_mean": r["oracle"]["corner_err_mean"],
            }
            for r in low_rows
        ],
    }

    # ---- 终端输出 ----
    print(f"\n[{split}] 系统层评估 (n={len(rows)}, image_size={image_size})")
    print("模型预测链路 vs Oracle(GT mask 同一后处理):")
    _print_agg("pred", pred_agg)
    _print_agg("oracle", oracle_agg)
    print("\n场景拆分 (模型预测链路):")
    for sname in ("all", "single_doc", "multi_doc"):
        a = subsets[sname]
        print(
            f"  {sname:10s} n={a['n_images']:4d} valid={a['n_valid']:4d} ({a['valid_rate']:.1%}) "
            f"quad_iou(valid)={a['quad_iou_valid']['mean']:.4f} "
            f"quad_iou(all)={a['quad_iou_all']['mean']:.4f} "
            f"corner_err_mean={a['corner_err_mean']['mean']:.2f}px"
        )
    print("\n按主文档 GT 面积分桶 (模型预测链路):")
    for bname, _, _ in AREA_BUCKETS:
        a = buckets[bname]
        print(
            f"  {bname:16s} n={a['n_images']:4d} valid={a['n_valid']:4d} "
            f"quad_iou(valid)={a['quad_iou_valid']['mean']:.4f} "
            f"quad_iou(all)={a['quad_iou_all']['mean']:.4f}"
        )
    print(
        f"\n低准确性样本 (四边形 IoU < {cfg.low_quad_iou_threshold:.2f} 或检测无效): "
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
        "paper_channel": fg_ch,
        **{k: v for k, v in pred_agg.items() if k not in ("status_counts",)},
        "status_counts": pred_agg["status_counts"],
        "subsets": subsets,
        "buckets": buckets,
        "oracle_summary": oracle_agg,
        "low_quad_iou_threshold": cfg.low_quad_iou_threshold,
        "n_low_precision": len(low_rows),
        "visualize": cfg.visualize,
        "config": asdict(cfg),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    oracle_metrics = {
        "ckpt": str(ckpt_path),
        "ckpt_stage": ckpt_meta.get("stage"),
        "ckpt_epoch": ckpt_meta.get("epoch"),
        "split": split,
        "n_images": len(rows),
        "image_size": image_size,
        "classes": classes.classes,
        "channel_names": names,
        "paper_channel": fg_ch,
        "mask_source": "GT main document mask (raw == raw.max()) at original image resolution",
        **{k: v for k, v in oracle_agg.items() if k not in ("status_counts",)},
        "status_counts": oracle_agg["status_counts"],
        "subsets": oracle_subsets,
        "buckets": oracle_buckets,
        "config": asdict(cfg),
    }
    oracle_metrics_path = out_dir / "oracle_metrics.json"
    oracle_metrics_path.write_text(
        json.dumps(oracle_metrics, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    low_json_path = out_dir / "low_precision.json"
    low_json_path.write_text(
        json.dumps(low_summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )

    def fmt(v) -> str:
        if v is None:
            return ""
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return str(v)
        if math.isnan(fv):
            return ""
        return f"{fv:.6f}"

    per_image_path = out_dir / "per_image.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.writer(f)
        wtr.writerow([
            "image", "width", "height", "area_frac", "bucket", "scene",
            "status", "valid", "confidence", "score", "mask_area_frac",
            "quad_iou", "quad_iou_all", "corner_err_mean", "corner_err_max", "corner_err_norm_mean",
            "oracle_status", "oracle_valid", "oracle_quad_iou", "oracle_quad_iou_all",
            "oracle_corner_err_mean", "oracle_corner_err_max",
        ])
        for r in rows:
            pg, og = r["pred"], r["oracle"]
            wtr.writerow([
                r["image"], r["width"], r["height"], f"{r['area_frac']:.6f}", r["bucket"], r["scene"],
                pg["status"], int(pg["valid"]), fmt(pg["confidence"]), fmt(pg["score"]),
                fmt(pg["mask_area_frac"]), fmt(pg["quad_iou"]), fmt(pg["quad_iou_all"]),
                fmt(pg["corner_err_mean"]), fmt(pg["corner_err_max"]), fmt(pg["corner_err_norm_mean"]),
                og["status"], int(og["valid"]), fmt(og["quad_iou"]), fmt(og["quad_iou_all"]),
                fmt(og["corner_err_mean"]), fmt(og["corner_err_max"]),
            ])

    print(f"\n[{split}] artifacts     : {out_dir}")
    print(f"  metrics     : {metrics_path}")
    print(f"  oracle      : {oracle_metrics_path}")
    print(f"  per-image   : {per_image_path}")
    print(f"  low json    : {low_json_path}")
    if cfg.visualize:
        print(f"  predict     : {predict_dir}  ({len(rows)} images)")
        print(f"  low vis     : {low_dir}  ({len(low_rows)} images)")

    return {
        "split": split,
        "n_images": len(rows),
        "n_low_precision": len(low_rows),
        "low_ratio": low_summary["ratio"],
        "status_counts": pred_agg["status_counts"],
        "pred": {
            "valid_rate": pred_agg["valid_rate"],
            "quad_iou_valid_mean": pred_agg["quad_iou_valid"]["mean"],
            "quad_iou_all_mean": pred_agg["quad_iou_all"]["mean"],
            "corner_err_mean": pred_agg["corner_err_mean"]["mean"],
            "pck_px": pred_agg["pck_px"],
            "success_rate_valid_and_iou_gt_0.9": pred_agg["success_rate_valid_and_iou_gt_0.9"],
        },
        "oracle": {
            "valid_rate": oracle_agg["valid_rate"],
            "quad_iou_valid_mean": oracle_agg["quad_iou_valid"]["mean"],
            "quad_iou_all_mean": oracle_agg["quad_iou_all"]["mean"],
            "corner_err_mean": oracle_agg["corner_err_mean"]["mean"],
            "pck_px": oracle_agg["pck_px"],
            "success_rate_valid_and_iou_gt_0.9": oracle_agg["success_rate_valid_and_iou_gt_0.9"],
        },
        "artifacts": str(out_dir),
    }


def main() -> None:
    args = parse_args()
    cfg = build_config(SYSTEM_EVAL_CONFIG, args)

    requested = str(cfg.split).lower().strip()
    if requested == "all":
        splits = ["val", "test"]
    elif requested in ("val", "test"):
        splits = [requested]
    else:
        raise ValueError(f"split 只能是 val / test / all，收到 {cfg.split!r}")
    if requested != cfg.split:
        cfg = SystemEvalConfig(**{**asdict(cfg), "split": requested})

    print("effective system eval config:")
    for k, v in asdict(cfg).items():
        print(f"  {k:26s} = {v}")

    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp) and device.type == "cuda"
    model, classes, image_size, ckpt_meta, ckpt_path = load_model_for_eval(
        cfg.ckpt, device, cfg.image_size
    )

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
            "results": results,
            "config": asdict(cfg),
        }
        summary_path = run_root / "summary.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )
        print("\n=== all splits system summary ===")
        for sp in splits:
            r = results[sp]
            print(
                f"  {sp:6s} n={r['n_images']:4d} low={r['n_low_precision']:4d} "
                f"pred_valid={r['pred']['valid_rate']:.1%} "
                f"pred_iou(valid)={r['pred']['quad_iou_valid_mean']:.4f} "
                f"pred_iou(all)={r['pred']['quad_iou_all_mean']:.4f} "
                f"| oracle_valid={r['oracle']['valid_rate']:.1%} "
                f"oracle_iou(valid)={r['oracle']['quad_iou_valid_mean']:.4f} "
                f"oracle_iou(all)={r['oracle']['quad_iou_all_mean']:.4f}"
            )
        print(f"\nartifacts  : {run_root}")
        print(f"  summary  : {summary_path}")


if __name__ == "__main__":
    main()
