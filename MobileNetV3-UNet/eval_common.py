"""eval_model.py / eval_system.py 共用的评估工具。

包含：
- 配置覆盖（命令行 > config.py 默认值）、设备解析
- 统计汇总 summarize（mean / median / std / P5 / P95 / n）
- 按类别计算逐图 mask 指标、混淆矩阵累积
- 类别调色板、四宫格可视化（模型层）与绘制辅助
- 从 checkpoint 加载模型 / ClassConfig / image_size
"""

from __future__ import annotations

import argparse
import colorsys
import json
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from config import ClassConfig

ROOT = Path(__file__).resolve().parent

# 面积分桶（GT 前景/主文档像素占整图比例）
AREA_BUCKETS = [
    ("small(<10%)", 0.0, 0.10),
    ("medium(10-50%)", 0.10, 0.50),
    ("large(>50%)", 0.50, 1.01),
]

METRIC_NAMES = ("dice", "iou", "precision", "recall")


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def collect_overrides(args: argparse.Namespace, cfg_cls) -> dict:
    """从 argparse 结果中取出与配置 dataclass 同名的字段（None 表示未传）。"""
    keys = [f.name for f in fields(cfg_cls)]
    return {k: v for k, v in ((k, getattr(args, k, None)) for k in keys) if v is not None}


def build_config(default_cfg, args: argparse.Namespace):
    return replace(default_cfg, **collect_overrides(args, type(default_cfg)))


def parse_json_dict(text: str) -> dict:
    """argparse 用：把 JSON 字符串解析成 dict[str, float]。"""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"需要合法的 JSON 对象: {e}") from e
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError("需要 JSON 对象，例如 '{\"paper\":1.0}'")
    try:
        return {str(k): float(v) for k, v in obj.items()}
    except (TypeError, ValueError) as e:
        raise argparse.ArgumentTypeError(f"权重必须是数字: {e}") from e


def validate_score_weights(weights: dict[str, float], classes: ClassConfig) -> dict[str, float]:
    """校验 EvalConfig.score_weights：key 必须是已定义类别名，value 非负有限。"""
    if not isinstance(weights, dict) or not weights:
        raise ValueError("score_weights 必须是非空 dict[类别名, 权重]")
    out: dict[str, float] = {}
    for name, w in weights.items():
        if not classes.has_name(name):
            raise ValueError(f"score_weights 里的类别 {name!r} 未定义；现有类别: {classes.classes}")
        w = float(w)
        if not np.isfinite(w) or w < 0:
            raise ValueError(f"score_weights[{name!r}] 必须是非负有限数，收到 {w}")
        out[name] = w
    if sum(out.values()) <= 0:
        raise ValueError("score_weights 权重之和必须大于 0")
    return out


def summarize(values: np.ndarray) -> dict:
    """统计汇总：mean / median / std / p5 / p95 / n。空数组返回 NaN。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": float("nan"), "median": float("nan"), "std": float("nan"),
            "p5": float("nan"), "p95": float("nan"), "n": 0,
        }
    return {
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std()),
        "p5": float(np.percentile(arr, 5)),
        "p95": float(np.percentile(arr, 95)),
        "n": int(arr.size),
    }


def bucket_of(area_frac: float) -> str:
    for name, lo, hi in AREA_BUCKETS:
        if lo <= area_frac < hi:
            return name
    return AREA_BUCKETS[-1][0]


def weighted_metrics(
    values_by_name: dict[str, dict[str, float]],
    fg_names: list[str],
    weights: dict[str, float],
    metric_names: tuple[str, ...] = METRIC_NAMES,
) -> dict[str, float]:
    """对当前图中 GT 存在的前景类按 score_weights 加权平均。

    values_by_name: 只包含该图 GT 中存在的类别（absent 类不在里面）。
    weights 中未出现的类权重按 0 处理；若可用权重和为 0 返回 NaN。
    """
    ws: list[float] = []
    vals: dict[str, list[float]] = {m: [] for m in metric_names}
    for name in fg_names:
        if name not in values_by_name:
            continue
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        ws.append(w)
        for m in metric_names:
            vals[m].append(float(values_by_name[name][m]))
    if not ws:
        return {m: float("nan") for m in metric_names}
    tot = sum(ws)
    return {m: sum(w * v for w, v in zip(ws, vals[m])) / tot for m in metric_names}


# --------------------------------------------------------------------------- #
# 逐图 mask 指标 / 混淆矩阵
# --------------------------------------------------------------------------- #
@torch.no_grad()
def batch_class_stats(
    pred: torch.Tensor,
    gt: torch.Tensor,
    names: list[str],
    device: torch.device | None = None,
) -> dict[str, dict[str, torch.Tensor]]:
    """逐图逐类计算 mask 指标（1D CPU tensor，长度 B）。

    pred / gt: (B,H,W) long，类别索引 0..C-1。
    返回每个类别的 dice/iou/precision/recall/gt_area/pred_area/fp/fn/present。
    GT 不含该类时 present=False，对应指标无意义（由调用方跳过统计）。
    """
    stats: dict[str, dict[str, torch.Tensor]] = {}
    for ci, name in enumerate(names):
        p = pred == ci
        t = gt == ci
        p_flat = p.flatten(1)
        t_flat = t.flatten(1)
        inter = (p_flat & t_flat).sum(1).double()
        psum = p_flat.sum(1).double()
        tsum = t_flat.sum(1).double()
        dice = (2.0 * inter + 1e-7) / (psum + tsum + 1e-7)
        iou = (inter + 1e-7) / (psum + tsum - inter + 1e-7)
        prec = (inter + 1e-7) / (psum + 1e-7)
        rec = (inter + 1e-7) / (tsum + 1e-7)
        fp = psum - inter
        fn = tsum - inter
        stats[name] = {
            "dice": dice.cpu(),
            "iou": iou.cpu(),
            "precision": prec.cpu(),
            "recall": rec.cpu(),
            "gt_area": tsum.cpu(),
            "pred_area": psum.cpu(),
            "fp": fp.cpu(),
            "fn": fn.cpu(),
            "present": (tsum > 0).cpu(),
        }
    return stats


@torch.no_grad()
def confusion_counts(pred: torch.Tensor, gt: torch.Tensor, num_classes: int) -> torch.Tensor:
    """像素级混淆矩阵（行=GT，列=预测），返回 int64 的 (C*C,) 计数。

    pred / gt: (B,H,W) long；调用方自行累加到总计。
    """
    p = pred.flatten().to(torch.long).cpu()
    t = gt.flatten().to(torch.long).cpu()
    idx = t * num_classes + p
    return torch.bincount(idx, minlength=num_classes * num_classes)


# --------------------------------------------------------------------------- #
# 可视化工具
# --------------------------------------------------------------------------- #
# 背景用深色，前景类用高饱和亮色；索引顺序 = 模型通道顺序
_BASE_PALETTE = (
    (24, 24, 28),        # background
    (0, 190, 255),       # 第 1 个前景类（paper，青蓝）
    (255, 140, 0),       # 第 2 个前景类（橙，扩展多类时使用）
    (110, 230, 90),      # 后续类别：绿
    (190, 110, 255),     # 紫
    (255, 215, 0),       # 黄
    (255, 90, 140),      # 粉
    (0, 220, 180),       # 青绿
    (150, 150, 255),     # 淡蓝紫
)


def build_palette(n: int) -> np.ndarray:
    """生成 n 个类别的 RGB 调色板；超出内置数量时用 HSV 黄金角扩展，保证颜色不重复。"""
    colors = list(_BASE_PALETTE[:n])
    i = 0
    while len(colors) < n:
        h = (i * 0.618033988749895 + 0.07) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.72, 0.95)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
        i += 1
    return np.asarray(colors[:n], dtype=np.uint8)


def mask_to_rgb(mask: np.ndarray, palette: np.ndarray) -> np.ndarray:
    return palette[np.asarray(mask, dtype=np.int64)]


def error_to_rgb(pred: np.ndarray, gt: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """误差图：正确前景用暗化类别色；红=漏检，黄=背景误画成前景，洋红=前景类间混淆。"""
    pred = np.asarray(pred, dtype=np.int64)
    gt = np.asarray(gt, dtype=np.int64)
    h, w = gt.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:] = _BASE_PALETTE[0]
    dim = (palette.astype(np.float32) * 0.55).astype(np.uint8)
    correct = (pred == gt) & (gt > 0)
    out[correct] = dim[gt[correct]]
    out[(gt > 0) & (pred == 0)] = (235, 70, 70)                 # 漏检 FN
    out[(gt == 0) & (pred > 0)] = (255, 220, 0)                 # 误检 FP
    out[(gt > 0) & (pred > 0) & (pred != gt)] = (255, 70, 220)  # 前景类间混淆
    return out


def denormalize_image(image_t: torch.Tensor) -> np.ndarray:
    """把 Dataset 返回的 ImageNet 归一化 (3,H,W) CPU tensor 还原成 HxWx3 uint8。"""
    from datasets.rwmd import IMAGENET_MEAN, IMAGENET_STD

    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(3, 1, 1)
    img = (image_t.float() * std + mean).clamp(0.0, 1.0)
    return (img.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)


def _load_font(size: int = 16):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def draw_polygon_pil(
    img: Image.Image,
    points: np.ndarray,
    color: tuple[int, int, int],
    width: int = 2,
    closed: bool = True,
    markers: bool = True,
) -> None:
    """在 PIL 图片上画多边形/折线（points: Nx2）。"""
    pts = [(float(x), float(y)) for x, y in np.asarray(points, dtype=np.float32).reshape(-1, 2)]
    if len(pts) < 2:
        return
    draw = ImageDraw.Draw(img)
    seq = pts + [pts[0]] if closed else pts
    draw.line(seq, fill=color, width=width, joint="curve")
    if markers:
        r = max(2, width + 1)
        for x, y in pts:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=(0, 0, 0))


def add_panel_titles(canvas: Image.Image, positions: list[tuple[int, int]], labels: list[str], w: int) -> None:
    draw = ImageDraw.Draw(canvas)
    font = _load_font(max(11, min(16, w // 32)))
    for (x, y), text in zip(positions, labels):
        draw.text(
            (x + 8, y + 8), text, fill=(255, 255, 255), font=font,
            stroke_width=2, stroke_fill=(0, 0, 0),
        )


def render_quad(
    image_t: torch.Tensor,
    gt: np.ndarray,
    pred: np.ndarray,
    palette: np.ndarray,
    macro_iou: float | None = None,
) -> Image.Image:
    """原图 / GT mask / 预测 mask / 误差图 拼成 2×2 四宫格（模型层评估用）。"""
    img_np = denormalize_image(image_t)
    panels = [
        Image.fromarray(img_np),
        Image.fromarray(mask_to_rgb(gt, palette)),
        Image.fromarray(mask_to_rgb(pred, palette)),
        Image.fromarray(error_to_rgb(pred, gt, palette)),
    ]
    h, w = gt.shape
    gap = 4
    canvas = Image.new("RGB", (2 * w + gap, 2 * h + gap), (10, 10, 10))
    positions = [(0, 0), (w + gap, 0), (0, h + gap), (w + gap, h + gap)]
    for panel, pos in zip(panels, positions):
        canvas.paste(panel, pos)

    pred_title = "pred mask"
    if macro_iou is not None and not np.isnan(macro_iou):
        pred_title += f"  macro IoU {macro_iou:.3f}"
    labels = [
        "image",
        "GT mask",
        pred_title,
        "diff  red=miss  yellow=extra  magenta=mix",
    ]
    add_panel_titles(canvas, positions, labels, w)
    return canvas


def save_visual(canvas: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".png":
        canvas.save(path, format="PNG", compress_level=3)
    else:
        canvas.save(path)


# --------------------------------------------------------------------------- #
# checkpoint / 模型加载
# --------------------------------------------------------------------------- #
def infer_num_classes(state: dict) -> int:
    """从输出头权重形状推断模型通道数。"""
    w = state.get("segmentation_head.0.weight") if isinstance(state, dict) else None
    if w is None or not hasattr(w, "shape") or len(w.shape) < 1:
        raise KeyError("state_dict 里找不到 segmentation_head.0.weight，无法推断类别通道数")
    return int(w.shape[0])


def load_model_for_eval(ckpt: str | Path, device: torch.device, image_size_override: int | None = None):
    """加载 checkpoint、构建模型并恢复类别/尺寸信息。

    返回 (model, classes, image_size, ckpt_meta, ckpt_path)；
    ckpt_meta 含 stage / epoch / val_dice / val_iou。
    """
    from models.unet import build_model

    ckpt_path = Path(ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到权重文件: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    saved_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) and isinstance(ckpt.get("config"), dict) else {}
    ckpt_meta = {
        "stage": ckpt.get("stage") if isinstance(ckpt, dict) else None,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "val_dice": ckpt.get("val_dice") if isinstance(ckpt, dict) else None,
        "val_iou": ckpt.get("val_iou") if isinstance(ckpt, dict) else None,
    }

    image_size = image_size_override if image_size_override is not None else int(saved_cfg.get("image_size", 512))
    num_classes = infer_num_classes(state)
    if "classes" not in saved_cfg:
        raise RuntimeError("存档 config 里没有 classes（旧版单类模型不再支持），请用二类模型重新训练后再评估。")
    classes = ClassConfig(dict(saved_cfg["classes"]))
    if classes.num_classes != num_classes:
        raise RuntimeError(
            f"存档输出头是 {num_classes} 通道，但 config 里的 classes={classes.classes} "
            f"推导出 {classes.num_classes} 类，配置不一致。"
        )

    model = build_model(pretrained=False, classes=num_classes)
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model, classes, image_size, ckpt_meta, ckpt_path
