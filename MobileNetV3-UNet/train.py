"""训练 MobileNetV3-Small-UNet 文档分割模型。

训练参数统一放在 config.py 的 TrainConfig 里；命令行参数只做覆盖，优先级：
    命令行 > config.CONFIG > 字段默认值

流程：
  阶段 1: 冻结编码器，只训解码器+输出头（默认 lr=1e-3，3 epoch）
  阶段 2: 解冻全部参数，小学习率微调（默认 lr=3e-4，25 epoch）
  每个 epoch 在 val 上算 Dice/IoU：每个 epoch 都存一份到 <ckpt_dir>/epochs/，
  同时按 val_dice 更新 best.pt，并每轮覆盖写 last.pt。
  所有 .pt 都是同一种完整存档（权重+优化器/调度器+best_dice+history+config），
  任意一个都能直接 --resume 接着往后训；部署/导出时只取其中的 "model" 键即可

用法（项目根目录）：
    python train.py                                  # 按 config.py 完整训练
    python train.py --epochs-stage2 10 --lr-finetune 1e-4   # 临时覆盖部分参数
    python train.py --overfit-one-batch --steps 60   # 单 batch 过拟合冒烟测试（不保存权重）
    python train.py --epochs-stage1 1 --epochs-stage2 0     # 快速跑通检查
    python train.py --resume                         # 从 <ckpt_dir>/last.pt 断点续训
    python train.py --resume checkpoints_2class/last.pt     # 指定权重文件续训
"""

from __future__ import annotations

import os

# 同 datasets/rwmd.py：限制 OpenBLAS 线程数，避免多进程 worker 下内存分配失败。
# 必须在 import numpy 之前设置（子进程 spawn 时会重新执行本文件顶层代码）。
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import logging
import math
import random
import shutil
import sys
import time
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from config import TRAIN_CONFIG, ClassConfig, TrainConfig
from datasets.rwmd import build_dataloader
# 注意：models.unet 在函数内部再 import。DataLoader 子进程(spawn)会重新执行本文件顶层代码，
# 放顶层会让每个 worker 都白加载一遍 timm/smp；放进函数则只有主进程加载。

ROOT = Path(__file__).resolve().parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


log = logging.getLogger("train")


def setup_logging(log_dir: Path) -> Path:
    """同时输出到控制台(stdout)和按日期命名的日志文件：<log_dir>/YYYY-MM-DD.log（追加写）。"""
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{time.strftime('%Y-%m-%d')}.log"

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()

    file_h = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_h.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s", "%Y-%m-%d %H:%M:%S"))
    console_h = logging.StreamHandler(sys.stdout)
    console_h.setFormatter(logging.Formatter("%(message)s"))
    root.addHandler(file_h)
    root.addHandler(console_h)
    return log_file


def collect_resources(device: torch.device) -> dict:
    """采集内存/显存占用：进程树(含 DataLoader worker) RSS、系统可用内存、CUDA 显存。"""
    info: dict[str, float] = {}
    try:
        proc = psutil.Process()
        rss_main = proc.memory_info().rss
        rss_tree = rss_main
        for c in proc.children(recursive=True):
            try:
                rss_tree += c.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        vm = psutil.virtual_memory()
        info.update(
            ram_main_gb=rss_main / 1024**3,
            ram_tree_gb=rss_tree / 1024**3,
            sys_free_gb=vm.available / 1024**3,
            sys_total_gb=vm.total / 1024**3,
        )
    except Exception:
        pass

    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(idx)
        info.update(
            vram_alloc_gb=torch.cuda.memory_allocated(idx) / 1024**3,
            vram_reserved_gb=torch.cuda.memory_reserved(idx) / 1024**3,
            vram_peak_gb=torch.cuda.max_memory_allocated(idx) / 1024**3,
            gpu_used_gb=(total - free) / 1024**3,
            gpu_total_gb=total / 1024**3,
        )
    return info


# --------------------------------------------------------------------------- #
# 损失与指标
def build_class_weight(cfg: TrainConfig, cc: ClassConfig, device: torch.device) -> torch.Tensor | None:
    """把 config.class_weight（按类别名的 dict）转成按通道顺序排列的 CE weight tensor。"""
    if not cfg.class_weight:
        return None
    unknown = [k for k in cfg.class_weight if k not in cc.channel_names]
    if unknown:
        raise ValueError(
            f"class_weight 里有未定义的类别名 {unknown}；可用类别: {list(cc.channel_names)}"
        )
    weights = []
    for name in cc.channel_names:
        w = float(cfg.class_weight.get(name, 1.0))
        if w < 0:
            raise ValueError(f"class_weight[{name!r}] 不能为负数，收到 {w}")
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float32, device=device)


# --------------------------------------------------------------------------- #
def seg_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ce_weight: float = 1.0,
    dice_weight: float = 1.0,
    class_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """多类分割损失：CrossEntropy(softmax) + 逐类 soft Dice（逐样本逐类算再平均）。

    logits: (B,C,H,W) 未过 softmax
    targets: (B,H,W) long，取值 0..C-1（连续的通道索引）
    """
    ce = F.cross_entropy(logits, targets, weight=class_weight)

    probs = torch.softmax(logits, dim=1)
    c = logits.size(1)
    onehot = F.one_hot(targets, num_classes=c).permute(0, 3, 1, 2).float()
    dims = (1, 2, 3) if probs.ndim == 4 else (1, 2)
    inter = (probs * onehot).sum(dim=dims)
    dice = (2.0 * inter + 1.0) / (probs.sum(dim=dims) + onehot.sum(dim=dims) + 1.0)
    dice_loss = (1.0 - dice).mean()

    return ce_weight * ce + dice_weight * dice_loss


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    use_amp: bool = False,
    channel_names: tuple[str, ...] | list[str] | None = None,
    desc: str = "val",
) -> dict:
    """语义分割评估：argmax 得到类别图，逐图逐前景类算 Dice/IoU。

    返回:
        dice / iou : 每图先对“该图 GT 中存在的前景类”取平均，再对图片取均值
                     （背景类不参与选 best；二类时即 paper  Dice）
        per_class  : {类别名: {"dice": 均值, "iou": 均值}}（仅对 GT 含该类的图统计）
        n          : 参与统计的图片数
    """
    model.eval()
    if channel_names is None:
        from config import CLASS_CONFIG
        channel_names = CLASS_CONFIG.channel_names
    channel_names = tuple(channel_names)
    fg_channels = [ch for ch, name in enumerate(channel_names) if name != "background"]

    img_dices, img_ious = [], []
    cls_dice_sum = {ch: 0.0 for ch in range(len(channel_names))}
    cls_iou_sum = {ch: 0.0 for ch in range(len(channel_names))}
    cls_cnt = {ch: 0 for ch in range(len(channel_names))}

    for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)          # (B,S,S) long
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(x)
        pred = logits.float().argmax(dim=1)                      # (B,S,S)
        bs = pred.size(0)
        dims = (1, 2)
        per_img_dice = torch.zeros(bs, device=device)
        per_img_iou = torch.zeros(bs, device=device)
        per_img_cnt = torch.zeros(bs, device=device)

        for ch in fg_channels:
            p = pred == ch
            t = y == ch
            inter = (p & t).sum(dim=dims).double()
            psum = p.sum(dim=dims).double()
            tsum = t.sum(dim=dims).double()
            valid = tsum > 0
            if not valid.any():
                continue
            dice = (2.0 * inter + 1e-7) / (psum + tsum + 1e-7)
            iou = (inter + 1e-7) / (psum + tsum - inter + 1e-7)
            cls_dice_sum[ch] += float(dice[valid].sum().item())
            cls_iou_sum[ch] += float(iou[valid].sum().item())
            cls_cnt[ch] += int(valid.sum().item())
            per_img_dice += dice * valid
            per_img_iou += iou * valid
            per_img_cnt += valid.double()

        ok = per_img_cnt > 0
        if ok.any():
            img_dices.append((per_img_dice[ok] / per_img_cnt[ok]).cpu())
            img_ious.append((per_img_iou[ok] / per_img_cnt[ok]).cpu())

    if img_dices:
        d_all = torch.cat(img_dices)
        i_all = torch.cat(img_ious)
        dice_mean, iou_mean, n = d_all.mean().item(), i_all.mean().item(), int(d_all.numel())
    else:
        dice_mean, iou_mean, n = float("nan"), float("nan"), 0

    per_class = {}
    for ch, name in enumerate(channel_names):
        if cls_cnt[ch] > 0:
            per_class[name] = {"dice": cls_dice_sum[ch] / cls_cnt[ch], "iou": cls_iou_sum[ch] / cls_cnt[ch]}
        else:
            per_class[name] = {"dice": float("nan"), "iou": float("nan")}
    return {"dice": dice_mean, "iou": iou_mean, "n": n, "per_class": per_class}


# --------------------------------------------------------------------------- #
# 训练一个 epoch
# --------------------------------------------------------------------------- #
def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    ce_weight: float,
    dice_weight: float,
    class_weight: torch.Tensor | None = None,
    desc: str = "train",
) -> float:
    model.train()
    total_loss, n = 0.0, 0
    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for batch in pbar:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss = seg_loss(
                logits, y, ce_weight=ce_weight, dice_weight=dice_weight, class_weight=class_weight
            )
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        n += bs
        pbar.set_postfix(loss=f"{total_loss / max(n, 1):.4f}")
    return total_loss / max(n, 1)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    stage: str,
    best_dice: float,
    metrics: dict,
    cfg: TrainConfig,
    history: list[dict],
) -> None:
    """统一的完整存档格式（epoch 存档 / best.pt / last.pt 都用它）。

    包含 model + optimizer + scheduler + best_dice + history + config，
    因此任意一个 .pt 都能直接 `--resume <path>` 接着往后训。
    部署/导出时只需要里面的 "model" 键，其余字段忽略即可。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "stage": stage,
            "epoch": epoch,
            "best_dice": best_dice,
            "val_dice": metrics["dice"],
            "val_iou": metrics["iou"],
            "config": asdict(cfg),
            "history": history,
        },
        path,
    )


# --------------------------------------------------------------------------- #
# 主训练流程
# --------------------------------------------------------------------------- #
def train(cfg: TrainConfig, resume: str | None = None, overrides: dict | None = None) -> None:
    set_seed(cfg.seed)

    # ---- 断点续训：先定位 ckpt 目录，再读存档 ----
    ckpt_dir = Path(cfg.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    resume_ckpt = None
    if resume:
        rp = Path(resume)
        if not rp.is_absolute() and not rp.exists():
            rp = ckpt_dir / rp
        if not rp.exists():
            raise FileNotFoundError(f"找不到续训权重: {rp}")
        resume_ckpt = torch.load(rp, map_location="cpu", weights_only=False)
        saved_cfg = resume_ckpt.get("config", {})
        if not isinstance(saved_cfg, dict) or "classes" not in saved_cfg or "ce_weight" not in saved_cfg:
            raise RuntimeError(
                "该存档 config 与当前二类模型（background/paper）不兼容。\n"
                "请换一个新的 --ckpt-dir 从头训练。"
            )
        saved_classes = saved_cfg.get("classes", {})
        if not isinstance(saved_classes, dict) or set(saved_classes.values()) != {"background", "paper"}:
            raise RuntimeError(
                f"该存档类别结构为 {saved_classes!r}，与当前二类模型（background/paper）不一致，无法续训。\n"
                "请换一个新的 --ckpt-dir 从头训练。"
            )
        # 续训以存档里的 config 为底（保证类别映射/lr 调度/阶段划分和存档时一致），
        # 命令行显式传入的参数仍然可以覆盖它
        cfg = replace(TrainConfig(**saved_cfg), **(overrides or {}))
        log.info(
            f"resume from {rp}  (stage={resume_ckpt['stage']} epoch={resume_ckpt['epoch']} "
            f"val_dice={resume_ckpt['val_dice']:.4f})"
        )
    ckpt_dir = Path(cfg.ckpt_dir)
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir

    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp) and device.type == "cuda"
    cc = cfg.class_config  # 类别字典：通道数、标签映射、日志名称都从它来
    class_weight_t = build_class_weight(cfg, cc, device)

    log.info("effective config:")
    for k, v in asdict(cfg).items():
        log.info(f"  {k:15s} = {v}")
    log.info(f"classes: {cc.classes}  num_classes={cc.num_classes}  channel_names={list(cc.channel_names)}")
    log.info(
        f"class_weight(CE): "
        + (
            "None (uniform)"
            if cfg.class_weight is None
            else f"{cfg.class_weight} -> tensor {class_weight_t.tolist()}"
        )
    )
    log.info(f"device={device}  amp={use_amp}  torch={torch.__version__}  cuda={torch.version.cuda}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        log.info(f"gpu={torch.cuda.get_device_name(device)}  vram_total={props.total_memory / 1024**3:.1f}GB")

    # DataLoader（Windows 下多进程要求入口在 __main__ 保护里，这个文件已满足）
    aug_probs = {
        "hflip_p": cfg.aug_hflip_p,
        "vflip_p": cfg.aug_vflip_p,
        "rot90_p": cfg.aug_rot90_p,
        "affine_p": cfg.aug_affine_p,
        "color_p": cfg.aug_color_p,
    }
    train_loader = build_dataloader(
        split="train", batch_size=cfg.batch_size, image_size=cfg.image_size,
        num_workers=cfg.num_workers, persistent_workers=cfg.persistent_workers, classes=cc,
        augment=cfg.augment, augment_probs=aug_probs,
    )
    val_loader = build_dataloader(
        split="val", batch_size=cfg.batch_size, image_size=cfg.image_size,
        num_workers=cfg.val_num_workers, shuffle=False, persistent_workers=cfg.persistent_workers,
        classes=cc,
    )
    log.info(
        f"train={len(train_loader.dataset)}(workers={cfg.num_workers})  "
        f"val={len(val_loader.dataset)}(workers={cfg.val_num_workers})  steps/epoch={len(train_loader)}  "
        f"augment={cfg.augment} {aug_probs if cfg.augment else ''}"
    )

    from models.unet import build_model

    model = build_model(pretrained=True, classes=cc.num_classes).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model"])
        log.info("model weights restored from checkpoint")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = -1.0
    best_stage: str | None = None
    best_ep: int | None = None
    stop_info: dict | None = None
    best_path = ckpt_dir / "best.pt"
    last_path = ckpt_dir / "last.pt"
    history = []
    start_stage_idx, start_ep = 0, 1

    stages = [
        ("stage1", cfg.epochs_stage1, cfg.lr_head, True),       # 冻结编码器
        ("stage2", cfg.epochs_stage2, cfg.lr_finetune, False),  # 全部解冻
    ]

    if resume_ckpt is not None:
        # epoch 存档(mode-only)可能没有 best_dice/history 字段，给个兜底默认值
        best_dice = float(resume_ckpt.get("best_dice", resume_ckpt.get("val_dice", -1.0)))
        history = list(resume_ckpt.get("history", []))
        stage_names = [s[0] for s in stages]
        if resume_ckpt["stage"] in stage_names:
            start_stage_idx = stage_names.index(resume_ckpt["stage"])
            start_ep = int(resume_ckpt["epoch"]) + 1

    for s_idx, (stage_name, epochs, lr, freeze_encoder) in enumerate(stages):
        if epochs <= 0 or s_idx < start_stage_idx:
            continue

        for p in model.parameters():
            p.requires_grad = True
        if freeze_encoder:
            for p in model.encoder.parameters():
                p.requires_grad = False
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.info(
            f"\n=== {stage_name}: epochs={epochs} lr={lr:.1e} "
            f"frozen_encoder={freeze_encoder} trainable_params={n_train/1e6:.2f}M ==="
        )

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=cfg.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

        # 续训时，如果正好停在当前阶段中间，恢复优化器/调度器状态（AdamW 一阶二阶矩、lr 进度）
        first_ep = start_ep if s_idx == start_stage_idx else 1
        if (
            resume_ckpt is not None
            and s_idx == start_stage_idx
            and first_ep <= epochs
            and "optimizer" in resume_ckpt
        ):
            optimizer.load_state_dict(resume_ckpt["optimizer"])
            saved_epochs = resume_ckpt["config"].get(
                "epochs_stage1" if stage_name == "stage1" else "epochs_stage2"
            )
            if "scheduler" in resume_ckpt and saved_epochs == epochs:
                scheduler.load_state_dict(resume_ckpt["scheduler"])
                log.info(f"  restored optimizer/scheduler state, continue from epoch {first_ep}")
            else:
                # 阶段总 epoch 数被改了（比如续训时想多训几轮），按新的总轮数重建余弦调度
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)
                log.info(
                    f"  restored optimizer state; epochs changed ({saved_epochs} -> {epochs}), "
                    f"rebuild lr scheduler, continue from epoch {first_ep}"
                )
        elif resume_ckpt is not None and s_idx == start_stage_idx and first_ep <= epochs:
            log.info(f"  checkpoint 里没有 optimizer 状态，从 epoch {first_ep} 用新优化器/调度器继续")

        # 早停状态：按 val_dice 判断“显著提升”，提升不超过 min_delta 就累计 patience
        es_best = best_dice
        es_patience = 0

        for ep in range(first_ep, epochs + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            train_loss = train_one_epoch(
                model, train_loader, optimizer, scaler, device, use_amp, cfg.ce_weight, cfg.dice_weight,
                class_weight=class_weight_t, desc=f"{stage_name} {ep:02d}/{epochs:02d} train",
            )
            t_train = time.time() - t0
            cur_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            t1 = time.time()
            # 语义分割评估：通道名取自 ClassConfig（默认 background/paper）
            metrics = evaluate(
                model, val_loader, device, use_amp=use_amp, channel_names=cc.channel_names,
                desc=f"{stage_name} {ep:02d}/{epochs:02d} val",
            )
            t_val = time.time() - t1
            dt = time.time() - t0

            improved = metrics["dice"] > best_dice
            if improved:
                best_dice = metrics["dice"]
                best_stage, best_ep = stage_name, ep

            # 早停计数：只有提升超过 early_stop_min_delta 才算“变好”，否则累计 patience
            if metrics["dice"] > es_best + cfg.early_stop_min_delta:
                es_best = metrics["dice"]
                es_patience = 0
            else:
                es_patience += 1

            steps = len(train_loader)
            it_s = steps / max(t_train, 1e-9)
            img_s = len(train_loader.dataset) / max(t_train, 1e-9)
            res = collect_resources(device)

            paper_dice = metrics["per_class"].get("paper", {}).get("dice", float("nan"))

            def _fmt(v: float) -> str:
                return "n/a" if math.isnan(v) else f"{v:.4f}"

            log.info(
                f"[{stage_name} {ep:02d}/{epochs:02d}] loss={train_loss:.4f} "
                f"val_dice={metrics['dice']:.4f} val_iou={metrics['iou']:.4f} "
                f"(paper={_fmt(paper_dice)}) "
                f"best={best_dice:.4f} lr={cur_lr:.2e} | time={dt:.1f}s "
                f"(train {t_train:.1f}s, val {t_val:.1f}s) | {steps} steps, {it_s:.1f} it/s, {img_s:.0f} img/s"
            )
            mem_parts = []
            if "ram_main_gb" in res:
                mem_parts.append(
                    f"RAM main={res['ram_main_gb']:.2f}GB tree={res['ram_tree_gb']:.2f}GB "
                    f"sys_free={res['sys_free_gb']:.1f}/{res['sys_total_gb']:.1f}GB"
                )
            if "vram_alloc_gb" in res:
                mem_parts.append(
                    f"VRAM alloc={res['vram_alloc_gb']:.2f} res={res['vram_reserved_gb']:.2f} "
                    f"peak={res['vram_peak_gb']:.2f}GB gpu={res['gpu_used_gb']:.1f}/{res['gpu_total_gb']:.1f}GB"
                )
            if mem_parts:
                log.info("        mem: " + " | ".join(mem_parts))

            ep_record = {
                "stage": stage_name,
                "epoch": ep,
                "loss": train_loss,
                **{k: metrics[k] for k in ("dice", "iou")},
                "paper_dice": None if math.isnan(paper_dice) else paper_dice,
                "lr": cur_lr,
                "time_s": dt,
                "train_time_s": t_train,
                "val_time_s": t_val,
                "it_per_s": it_s,
                "img_per_s": img_s,
                **{k: round(float(v), 4) for k, v in res.items()},
            }
            history.append(ep_record)

            # 统一格式的完整存档（权重 + 优化器/调度器 + best_dice + history）：
            # 任意 epoch 存档 / best.pt / last.pt 都能直接 --resume 往后训
            ep_path = ckpt_dir / "epochs" / f"{stage_name}_ep{ep:02d}.pt"
            if cfg.save_every_epoch:
                save_checkpoint(
                    ep_path, model, optimizer, scheduler, ep, stage_name, best_dice, metrics, cfg, history
                )

            if improved:
                if cfg.save_every_epoch:
                    # best.pt 是当前这个 epoch 存档的副本（内容完全一致）
                    best_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ep_path, best_path)
                else:
                    save_checkpoint(
                        best_path, model, optimizer, scheduler, ep, stage_name, best_dice, metrics, cfg, history
                    )
                log.info(f"  -> new best val_dice={best_dice:.4f}, saved {best_path}")

            # last.pt：每轮覆盖写，默认 --resume 用它（内容与最新 epoch 存档相同）
            save_checkpoint(
                last_path, model, optimizer, scheduler, ep, stage_name, best_dice, metrics, cfg, history
            )

            # 早停只在 stage2 生效（stage1 是冻结编码器的固定预热）
            if cfg.early_stop and stage_name == "stage2" and es_patience >= cfg.early_stop_patience:
                stop_info = {
                    "stage": stage_name,
                    "epoch": ep,
                    "total_epochs": epochs,
                    "patience": es_patience,
                    "min_delta": cfg.early_stop_min_delta,
                }
                log.info(
                    f"early stop triggered: {stage_name} ep{ep:02d}/{epochs:02d}, "
                    f"val_dice no improvement > {cfg.early_stop_min_delta} for "
                    f"{cfg.early_stop_patience} consecutive epochs "
                    f"(best val_dice={best_dice:.4f} @ {best_stage} ep{best_ep})"
                )
                break

        if stop_info is not None:
            break

    # 训练历史落盘，方便后面画曲线
    hist_path = ckpt_dir / "history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    if stop_info is not None:
        log.info(
            f"\ndone (early stopped at {stop_info['stage']} ep{stop_info['epoch']:02d}/{stop_info['total_epochs']:02d}: "
            f"no improvement > {stop_info['min_delta']} for {stop_info['patience']} epochs). "
            f"best val_dice={best_dice:.4f} @ {best_stage} ep{best_ep}  checkpoint={best_path}  "
            f"last={last_path}  history={hist_path}"
        )
    else:
        log.info(
            f"\ndone (reached epoch limit). best val_dice={best_dice:.4f} @ {best_stage} ep{best_ep}  "
            f"checkpoint={best_path}  last={last_path}  history={hist_path}"
        )


# --------------------------------------------------------------------------- #
# 冒烟测试：单 batch 过拟合（行为开关，不属于训练配置）
# --------------------------------------------------------------------------- #
def overfit_one_batch(cfg: TrainConfig, steps: int, lr: float) -> None:
    """只取一个 batch 反复训练，loss 应能降到接近 0。用来验证损失/mask/模型链路是否正确。"""
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = bool(cfg.amp) and device.type == "cuda"
    cc = cfg.class_config

    loader = build_dataloader(
        split="train", batch_size=cfg.batch_size, image_size=cfg.image_size, num_workers=0, shuffle=True,
        classes=cc,
    )
    batch = next(iter(loader))
    x = batch["image"].to(device)
    y = batch["mask"].to(device)
    log.info(
        f"overfit batch: image={tuple(x.shape)} mask={tuple(y.shape)} "
        f"targets={torch.unique(y).tolist()} device={device} amp={use_amp}"
    )

    from models.unet import build_model

    model = build_model(pretrained=True, classes=cc.num_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    class_weight_t = build_class_weight(cfg, cc, device)
    fg_channels = [ch for ch, name in enumerate(cc.channel_names) if name != "background"]

    first_loss, last_loss = None, None
    pbar = tqdm(range(1, steps + 1), desc="overfit", leave=False, dynamic_ncols=True)
    for step in pbar:
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            logits = model(x)
            loss = seg_loss(
                logits, y, ce_weight=cfg.ce_weight, dice_weight=cfg.dice_weight, class_weight=class_weight_t
            )
        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        last_loss = loss.item()
        if first_loss is None:
            first_loss = last_loss
        with torch.no_grad():
            pred = logits.float().argmax(dim=1)
            ds = []
            for ch in fg_channels:
                p, t = pred == ch, y == ch
                if int(t.sum().item()) == 0:
                    continue
                inter = (p & t).sum().float()
                ds.append(float((2 * inter + 1e-7) / (p.sum().float() + t.sum().float() + 1e-7)))
            dice = sum(ds) / len(ds) if ds else float("nan")
        pbar.set_postfix(loss=f"{last_loss:.4f}", dice=f"{dice:.4f}")

    log.info(f"overfit: loss {first_loss:.4f} -> {last_loss:.4f}")
    if last_loss > 0.1 * first_loss:
        log.warning("loss 下降不明显，检查损失或 mask 是否正常")


# --------------------------------------------------------------------------- #
# 参数解析：config.py 打底，命令行只做覆盖
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="训练 MobileNetV3-Small-UNet 文档分割（默认值来自 config.py）")

    # 训练配置项：默认 None，表示“不覆盖，用 config.py 里的值”
    g = ap.add_argument_group("训练配置覆盖（不传则用 config.py 的 CONFIG）")
    g.add_argument("--image-size", type=int, default=None)
    g.add_argument("--batch-size", type=int, default=None)
    g.add_argument("--num-workers", type=int, default=None)
    g.add_argument("--val-num-workers", type=int, default=None)
    g.add_argument(
        "--persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="worker 跨 epoch 复用（默认开）；--no-persistent-workers 恢复每轮重建",
    )
    g.add_argument("--epochs-stage1", type=int, default=None)
    g.add_argument("--lr-head", type=float, default=None)
    g.add_argument("--epochs-stage2", type=int, default=None)
    g.add_argument("--lr-finetune", type=float, default=None)
    g.add_argument("--weight-decay", type=float, default=None)
    g.add_argument("--ce-weight", type=float, default=None, help="CrossEntropy 损失权重（原 --bce-weight）")
    g.add_argument("--dice-weight", type=float, default=None)
    g.add_argument(
        "--class-weight",
        type=json.loads,
        default=None,
        help='CE 类别权重 JSON，按类别名，如 \'{"background":0.5,"paper":1.0}\'',
    )
    g.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="在线数据增强（默认开；--no-augment 关闭）",
    )
    g.add_argument("--aug-hflip-p", type=float, default=None)
    g.add_argument("--aug-vflip-p", type=float, default=None)
    g.add_argument("--aug-rot90-p", type=float, default=None)
    g.add_argument("--aug-affine-p", type=float, default=None)
    g.add_argument("--aug-color-p", type=float, default=None)
    g.add_argument(
        "--early-stop",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="早停（默认开；--no-early-stop 关闭）",
    )
    g.add_argument("--early-stop-patience", type=int, default=None)
    g.add_argument("--early-stop-min-delta", type=float, default=None)
    g.add_argument("--device", type=str, default=None, help="auto / cuda / cpu")
    g.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None, help="--amp 开启 / --no-amp 关闭")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--ckpt-dir", type=str, default=None)
    g.add_argument("--log-dir", type=str, default=None)
    g.add_argument(
        "--save-every-epoch",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="每个 epoch 都存一份权重到 <ckpt_dir>/epochs/（默认开）",
    )

    # 行为开关：切流程的，不是训练超参数，只留在命令行
    b = ap.add_argument_group("行为开关（仅命令行）")
    b.add_argument("--overfit-one-batch", action="store_true", help="单 batch 过拟合冒烟测试，不保存权重")
    b.add_argument("--steps", type=int, default=60, help="过拟合测试的训练步数")
    b.add_argument("--overfit-lr", type=float, default=1e-3, help="过拟合测试的学习率")
    b.add_argument(
        "--resume",
        nargs="?",
        const="last.pt",
        default=None,
        help="断点续训：--resume 用 <ckpt_dir>/last.pt；--resume <path> 指定权重文件",
    )
    return ap.parse_args()


def collect_overrides(args: argparse.Namespace) -> dict:
    """收集命令行里实际传入（非 None）的训练配置项。"""
    keys = [f.name for f in fields(TrainConfig)]
    return {k: v for k in keys if (v := getattr(args, k, None)) is not None}


def build_config(args: argparse.Namespace) -> TrainConfig:
    """用命令行里实际传入的值覆盖 config.CONFIG；没传的字段保持 config.py 的值。"""
    return replace(TRAIN_CONFIG, **collect_overrides(args))


if __name__ == "__main__":
    args = parse_args()
    overrides = collect_overrides(args)
    cfg = replace(TRAIN_CONFIG, **overrides)

    log_dir = Path(cfg.log_dir)
    if not log_dir.is_absolute():
        log_dir = ROOT / log_dir
    log_file = setup_logging(log_dir)
    log.info("=" * 78)
    log.info(f"run start | {time.strftime('%Y-%m-%d %H:%M:%S')} | argv: {' '.join(sys.argv)}")
    log.info(f"log file: {log_file}")

    try:
        if args.overfit_one_batch:
            overfit_one_batch(cfg, steps=args.steps, lr=args.overfit_lr)
        else:
            train(cfg, resume=args.resume, overrides=overrides)
    except Exception:
        log.exception("training failed with exception")
        raise
