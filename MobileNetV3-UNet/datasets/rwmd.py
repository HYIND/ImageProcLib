"""RWMD-Extended 数据处理。

包含两部分：
1. build_manifest(): 扫描 download/rwmd_extended，生成统一的 data/manifest.jsonl
   （把 JSON 里的四点规范化为 TL,TR,BR,BL 顺时针，并把训练的 10% 划作 val）。
2. RWMDDataset / build_dataloader(): 读 manifest、缩放到 512×512、归一化，
   返回 image / mask / quad 张量，供训练脚本直接使用。

用法（在项目根目录执行）：
    python -m datasets.rwmd                 # 生成 data/manifest.jsonl
    python -m datasets.rwmd --val-frac 0.1 --seed 42

    from datasets.rwmd import build_dataloader
    dl = build_dataloader(split="train", batch_size=8)
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

# DataLoader 的每个 worker 都会重新 import 本模块。OpenBLAS 默认按 CPU 核数给每个进程开
# 线程池（本机 16 核 × 多个 worker），内存吃紧时可直接让进程报
# "OpenBLAS error: Memory allocation still failed after 10 retries"。
# numpy 在这里只做小数组操作，用 1 个线程足够；必须在 import numpy 之前设置。
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from config import CLASS_CONFIG, ClassConfig

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "download" / "rwmd_extended"
DEFAULT_MANIFEST = ROOT / "data" / "manifest.jsonl"

# ImageNet 归一化参数（编码器用 timm 的 ImageNet 预训练权重）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 目录名 -> split 名
SPLIT_DIRS = (("train_resize", "train"), ("test_resize", "test"))


def canonicalize_quad(pts) -> np.ndarray:
    """把任意顺序的 4 个角点排成统一的 [TL, TR, BR, BL]（图像坐标系，顺时针）。

    RWMD-Extended 的 label JSON 多数是顺时针且从左上开始，但抽样发现有逆时针的，
    所以不能直接信任原始顺序，读入时统一在这里纠正。
    """
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    center = pts.mean(axis=0)
    # 图像坐标 y 向下，atan2 角度升序即从"最左"开始顺时针绕一圈
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]
    # 旋转列表，让 x+y 最小的点（最左上角）排第一
    start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def mask_to_classes(raw: np.ndarray, classes: ClassConfig = CLASS_CONFIG) -> np.ndarray:
    """RWMD 实例标号图 -> 模型通道索引图（uint8，取值 0..C-1）。

    二类规则（按 ClassConfig 里的名称查找，不写死 id）：
      - 背景像素(0)            -> "background" 通道
      - 所有非零实例（任意数量的文档）-> "paper" 通道
    即不再区分主文档/其他文档，所有文档区域统一当作前景 paper。

    返回的是压缩后的连续通道索引（由 ClassConfig.id_to_channel 映射），
    这样语义 id 即使跳号，标签仍然是 0..C-1 连续整数，可直接喂给 CrossEntropy。
    全 0 的异常 mask 直接返回全 "background"。
    """
    for req in ("background", "paper"):
        if not classes.has_name(req):
            raise ValueError(f"ClassConfig 缺少必需类别 {req!r}；现有: {classes.classes}")
    bg_ch = classes.channel_of_name("background")
    paper_ch = classes.channel_of_name("paper")

    cls = np.full(raw.shape, bg_ch, dtype=np.uint8)
    cls[raw > 0] = paper_ch
    return cls


def build_manifest(
    val_frac: float = 0.1,
    seed: int = 42,
    out: Path = DEFAULT_MANIFEST,
) -> list[dict]:
    """扫描 RWMD-Extended 并写出统一清单。

    注意：test_resize/label_points_resize.json 里包含全部 2526 个文件的 key，
    而 test_resize/img 只有 633 张，所以这里以 img/ 目录里的实际文件为准去查 JSON。
    train 的部分按 val_frac 随机切成 train / val（固定 seed，可复现）。
    """
    rng = random.Random(seed)
    items: list[dict] = []

    for dir_name, base_split in SPLIT_DIRS:
        d = SRC / dir_name
        labels = json.loads((d / "label_points_resize.json").read_text(encoding="utf-8"))
        img_dir, mask_dir = d / "img", d / "mask"

        names = sorted(p.name for p in img_dir.glob("*.png"))
        missing = [n for n in names if n not in labels]
        if missing:
            raise KeyError(f"{dir_name}: {len(missing)} 张图在 label JSON 里找不到，例如 {missing[:3]}")
        missing_mask = [n for n in names if not (mask_dir / n).exists()]
        if missing_mask:
            raise FileNotFoundError(f"{dir_name}: {len(missing_mask)} 张图缺 mask，例如 {missing_mask[:3]}")

        for name in names:
            if base_split == "train":
                split = "val" if rng.random() < val_frac else "train"
            else:
                split = "test"

            quad = canonicalize_quad(labels[name])
            items.append(
                {
                    "image": (img_dir / name).relative_to(ROOT).as_posix(),
                    "mask": (mask_dir / name).relative_to(ROOT).as_posix(),
                    "quad": np.round(quad, 2).tolist(),
                    "group": None,  # RWMD 无视频/文档分组信息
                    "split": split,
                    "source": "rwmd_ext",
                }
            )

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    counts = {}
    for it in items:
        counts[it["split"]] = counts.get(it["split"], 0) + 1
    print(f"wrote {len(items)} items -> {out}  splits={counts}")
    return items


def load_manifest(path: Path = DEFAULT_MANIFEST, source: str = "rwmd_ext") -> list[dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，先运行 `python -m datasets.rwmd` 生成")
    with path.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    return [it for it in items if it.get("source") == source]


class RWMDDataset(Dataset):
    """RWMD-Extended 语义分割数据集（2 类：background / paper）。

    每条样本返回 dict:
        image: float32 (3, S, S)  ImageNet 归一化
        mask : int64   (S, S)     类别图，0..C-1（通道索引，含义见 ClassConfig）
        quad : float32 (4, 2)     TL,TR,BR,BL，坐标已缩放到 S×S
        path : str                图片相对路径（调试用）

    实例标号图 -> 类别图的规则见 mask_to_classes()：
    背景 0 / paper=所有非零实例（不区分主文档与其他文档）。
    mask 缩放用最近邻，避免类别边界插出不存在的中间类别。
    """

    def __init__(
        self,
        manifest: Path = DEFAULT_MANIFEST,
        split: str = "train",
        image_size: int = 512,
        source: str = "rwmd_ext",
        classes: ClassConfig | None = None,
        augment: bool = False,
        augment_probs: dict[str, float] | None = None,
    ):
        self.root = ROOT
        self.image_size = image_size
        self.classes = classes if classes is not None else CLASS_CONFIG
        items = load_manifest(manifest, source=source)
        self.items = [it for it in items if it["split"] == split]
        if not self.items:
            raise ValueError(f"split={split!r} 在 {manifest} 中没有样本")

        self.augment = bool(augment)
        probs = {
            "hflip_p": 0.5,
            "vflip_p": 0.5,
            "rot90_p": 0.5,
            "affine_p": 0.5,
            "color_p": 0.7,
        }
        if augment_probs:
            unknown = set(augment_probs) - set(probs)
            if unknown:
                raise ValueError(f"未知的增强概率字段: {sorted(unknown)}")
            probs.update({k: float(v) for k, v in augment_probs.items()})
        for k, v in probs.items():
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"增强概率 {k} 必须在 [0, 1] 内，收到 {v}")
        self.aug_probs = probs

    def __len__(self) -> int:
        return len(self.items)

    def _augment(self, img: Image.Image, mask: np.ndarray) -> tuple[Image.Image, np.ndarray]:
        """在线随机增强：image 与类别图共用同一组几何随机参数。

        所有随机数都来自 torch 的 RNG（DataLoader worker 会为每个进程分配独立种子），
        因此同一个 seed 下整体可复现，每个 epoch/每张图的随机变体不同。
        """
        s = mask.shape[0]
        p = self.aug_probs
        bg_ch = self.classes.channel_of_name("background")

        if torch.rand(()).item() < p["hflip_p"]:
            img = TF.hflip(img)
            mask = np.ascontiguousarray(mask[:, ::-1])
        if torch.rand(()).item() < p["vflip_p"]:
            img = TF.vflip(img)
            mask = np.ascontiguousarray(mask[::-1, :])
        if torch.rand(()).item() < p["rot90_p"]:
            k = int(torch.randint(1, 4, ()).item())  # 1/2/3 个 90°，排除 0 度（无操作）
            img = TF.rotate(img, 90.0 * k)
            mask = np.ascontiguousarray(np.rot90(mask, k))

        if torch.rand(()).item() < p["affine_p"]:
            angle = float(torch.empty(()).uniform_(-10.0, 10.0).item())
            scale = float(torch.empty(()).uniform_(0.9, 1.1).item())
            tx = float(torch.empty(()).uniform_(-0.05, 0.05).item()) * s
            ty = float(torch.empty(()).uniform_(-0.05, 0.05).item()) * s
            img = TF.affine(
                img, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.BILINEAR, fill=0,
            )
            mask_pil = Image.fromarray(mask)
            mask_pil = TF.affine(
                mask_pil, angle=angle, translate=[tx, ty], scale=scale, shear=[0.0, 0.0],
                interpolation=TF.InterpolationMode.NEAREST, fill=bg_ch,
            )
            mask = np.asarray(mask_pil, dtype=np.uint8)

        if torch.rand(()).item() < p["color_p"]:
            brightness = 1.0 + float(torch.empty(()).uniform_(-0.3, 0.3).item())
            contrast = 1.0 + float(torch.empty(()).uniform_(-0.3, 0.3).item())
            saturation = 1.0 + float(torch.empty(()).uniform_(-0.3, 0.3).item())
            hue = float(torch.empty(()).uniform_(-0.05, 0.05).item())
            img = TF.adjust_brightness(img, brightness)
            img = TF.adjust_contrast(img, contrast)
            img = TF.adjust_saturation(img, saturation)
            img = TF.adjust_hue(img, hue)

        return img, mask

    def __getitem__(self, idx: int) -> dict:
        it = self.items[idx]
        s = self.image_size

        with Image.open(self.root / it["image"]) as im:
            img = im.convert("RGB")
        w, h = img.size

        raw = np.array(Image.open(self.root / it["mask"]))
        cls_map = mask_to_classes(raw, self.classes)

        img_r = img.resize((s, s), Image.Resampling.BILINEAR)
        mask_r = Image.fromarray(cls_map).resize((s, s), Image.Resampling.NEAREST)
        mask_arr = np.asarray(mask_r, dtype=np.uint8).copy()

        if self.augment:
            img_r, mask_arr = self._augment(img_r, mask_arr)

        # 四角点随 resize 同步缩放（注意：augment=True 时 quad 未跟随增强，仅调试/seg 训练不受影响；
        # 以后若用 quad 做角点监督，需要在这里同步应用同一组几何变换）
        quad = np.asarray(it["quad"], dtype=np.float32) * np.array([s / w, s / h], dtype=np.float32)

        image_t = TF.normalize(TF.to_tensor(img_r), IMAGENET_MEAN, IMAGENET_STD)
        mask_t = torch.from_numpy(mask_arr.astype(np.int64))

        return {
            "image": image_t,
            "mask": mask_t,
            "quad": torch.from_numpy(quad),
            "path": it["image"],
        }


def build_dataloader(
    split: str = "train",
    batch_size: int = 8,
    image_size: int = 512,
    manifest: Path = DEFAULT_MANIFEST,
    shuffle: bool | None = None,
    num_workers: int = 4,
    persistent_workers: bool = True,
    classes: ClassConfig | None = None,
    augment: bool = False,
    augment_probs: dict[str, float] | None = None,
) -> DataLoader:
    """按 split 构造 DataLoader；shuffle 默认训练集开、其余关。

    persistent_workers=True 时 worker 进程只在第一次迭代时启动，之后每个 epoch 复用，
    避免 Windows(spawn) 下每轮重新 import torch 等带来的启动延迟与内存峰值。
    augment=True 时启用在线随机增强（应只在训练集打开；val/test 保持关闭）。
    """
    ds = RWMDDataset(
        manifest=manifest, split=split, image_size=image_size, classes=classes,
        augment=augment, augment_probs=augment_probs,
    )
    if shuffle is None:
        shuffle = split == "train"
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=bool(persistent_workers) and num_workers > 0,
        pin_memory=True,
        drop_last=False,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 RWMD-Extended 的 data/manifest.jsonl")
    ap.add_argument("--val-frac", type=float, default=0.1, help="从训练集切出的验证集比例")
    ap.add_argument("--seed", type=int, default=42, help="划分随机种子")
    ap.add_argument("--out", type=Path, default=DEFAULT_MANIFEST)
    args = ap.parse_args()
    build_manifest(val_frac=args.val_frac, seed=args.seed, out=args.out)


if __name__ == "__main__":
    main()
