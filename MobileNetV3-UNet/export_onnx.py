"""把训练好的 MobileNetV3-Small-UNet 导出为 ONNX，并用 onnxruntime 做数值对齐验证。

模型输出是未经过激活的语义分割 logits（(N,C,H,W)，C 由存档 config 的 classes 决定，默认 2：
0 background / 1 paper），部署时：
    cls = argmax(logits, dim=1)          # 只需比较通道大小，等价于 softmax 后 argmax
    paper_mask = (cls == channel_of("paper"))   # 前景（所有纸张）mask
如需置信度，再对 logits 做 softmax 取对应类概率。
通道顺序与类别名的对应关系以存档 config 里的 classes 字典为准（ClassConfig 升序压缩）。

输入约定（与训练完全一致）：
    - NCHW float32，3×H×W，RGB 顺序，像素 /255
    - ImageNet 归一化：mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)
默认导出动态 batch/H/W（实测 333×501 等任意尺寸都可推理）。

配置优先级：命令行参数 > config.py 的 EXPORT_CONFIG。

用法（项目根目录）：
    python export_onnx.py                              # 按 config.py -> checkpoints_2class/best.pt, onnx/doc_unet.onnx
    python export_onnx.py --ckpt checkpoints_2class/epochs/stage2_ep29.pt --output onnx/model.onnx
    python export_onnx.py --no-dynamic                 # 固定 1x3x512x512
    python export_onnx.py --providers cpu --no-benchmark
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import asdict, fields, replace
from pathlib import Path

import numpy as np
import torch

from config import EXPORT_CONFIG, ClassConfig, ExportConfig

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="导出文档分割模型为 ONNX（默认值来自 config.py 的 EXPORT_CONFIG）")

    # 导出配置项：默认 None，表示“不覆盖，用 config.py 里的值”
    g = ap.add_argument_group("导出配置覆盖（不传则用 config.py 的 EXPORT_CONFIG）")
    g.add_argument("--ckpt", type=str, default=None, help="训练存档 .pt（只取其中的 model 权重）")
    g.add_argument("--output", type=str, default=None, help="输出 ONNX 路径")
    g.add_argument("--image-size", type=int, default=None, help="导出输入边长；不传则用存档 config 里的 image_size")
    g.add_argument("--opset", type=int, default=None, help="ONNX opset 版本")
    g.add_argument(
        "--dynamic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="动态 batch/H/W（默认开）；--no-dynamic 固定为 1×3×S×S",
    )
    g.add_argument(
        "--verify",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="用 onnxruntime 做数值对齐校验（默认开）",
    )
    g.add_argument("--verify-tolerance", type=float, default=None, help="对齐判定阈值 atol=rtol")
    g.add_argument(
        "--benchmark",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="测 ORT 单张推理耗时（默认开）",
    )
    g.add_argument("--benchmark-runs", type=int, default=None, help="计时重复次数")
    g.add_argument("--providers", type=str, default=None, help="auto（CUDA 优先）/ cpu / cuda")
    return ap.parse_args()


def collect_overrides(args: argparse.Namespace) -> dict:
    """收集命令行里实际传入（非 None）的导出配置项。"""
    keys = [f.name for f in fields(ExportConfig)]
    return {k: v for k in keys if (v := getattr(args, k, None)) is not None}


def build_config(args: argparse.Namespace) -> ExportConfig:
    """用命令行里实际传入的值覆盖 config.EXPORT_CONFIG；没传的字段保持 config.py 的值。"""
    return replace(EXPORT_CONFIG, **collect_overrides(args))


def resolve_providers(choice: str) -> list[str]:
    import onnxruntime as ort

    avail = ort.get_available_providers()
    if choice == "cpu":
        return ["CPUExecutionProvider"]
    if choice == "cuda":
        if "CUDAExecutionProvider" not in avail:
            raise RuntimeError(f"CUDAExecutionProvider 不可用，当前可用: {avail}")
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if choice != "auto":
        raise ValueError(f"未知 providers={choice!r}，可选 auto / cpu / cuda")
    providers = ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in avail:
        providers.insert(0, "CUDAExecutionProvider")
    return providers


def load_state_dict(ckpt_path: Path) -> tuple[dict, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        return ckpt["model"], ckpt
    return ckpt, {}


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    from models.unet import build_model

    print("effective export config:")
    for k, v in asdict(cfg).items():
        print(f"  {k:18s} = {v}")

    ckpt_path = Path(cfg.ckpt)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到权重文件: {ckpt_path}")

    state, meta = load_state_dict(ckpt_path)
    saved_cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    image_size = cfg.image_size if cfg.image_size is not None else int(saved_cfg.get("image_size", 512))

    # 通道数从输出头权重形状读取，类别映射读存档 config 里的 classes（与新训练一致）
    head_w = state.get("segmentation_head.0.weight") if isinstance(state, dict) else None
    if head_w is None:
        raise KeyError("state_dict 里找不到 segmentation_head.0.weight，无法推断类别通道数")
    num_classes = int(head_w.shape[0])
    if "classes" not in saved_cfg:
        raise RuntimeError("存档 config 里没有 classes（旧版单类模型不再支持），请重新训练后再导出。")
    classes = ClassConfig(dict(saved_cfg["classes"]))
    if classes.num_classes != num_classes:
        raise RuntimeError(
            f"存档输出头是 {num_classes} 通道，但 config 里的 classes={classes.classes} "
            f"推导出 {classes.num_classes} 类，配置不一致。"
        )

    model = build_model(pretrained=False, classes=num_classes)
    model.load_state_dict(state)
    model.eval()

    print(f"checkpoint : {ckpt_path}")
    if meta:
        print(
            f"             stage={meta.get('stage')} epoch={meta.get('epoch')} "
            f"val_dice={meta.get('val_dice', float('nan')):.4f}"
        )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params     : {n_params/1e6:.2f}M   image_size={image_size}  opset={cfg.opset}  dynamic={cfg.dynamic}")
    print(f"classes    : {classes.classes}  channel_names={list(classes.channel_names)}")

    output = Path(cfg.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, image_size, image_size)
    dynamic_axes = None
    if cfg.dynamic:
        dynamic_axes = {
            "image": {0: "batch", 2: "height", 3: "width"},
            "logits": {0: "batch", 2: "height", 3: "width"},
        }

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        # 当前环境未装 onnxscript，使用 TorchScript 版导出器（功能完整，仅有一条 DeprecationWarning）
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        torch.onnx.export(
            model,
            (dummy,),
            str(output),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes=dynamic_axes,
            opset_version=cfg.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    export_s = time.perf_counter() - t0
    size_mb = output.stat().st_size / 1e6
    print(f"exported   : {output}  ({size_mb:.2f} MB, {export_s:.1f}s)")

    # ---------------- 模型结构检查 ----------------
    import onnx

    onnx_model = onnx.load(str(output))
    onnx.checker.check_model(onnx_model)
    print("onnx.checker: OK")
    for v in onnx_model.graph.input:
        dims = [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
        print(f"input  : {v.name} {dims}")
    for v in onnx_model.graph.output:
        dims = [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
        print(f"output : {v.name} {dims}")

    if not (cfg.verify or cfg.benchmark):
        print("\n未开启 verify / benchmark，跳过推理校验。")
        return

    # ---------------- 数值对齐 + 耗时 ----------------
    import onnxruntime as ort

    providers = resolve_providers(cfg.providers)
    sess = ort.InferenceSession(str(output), providers=providers)
    in_name = sess.get_inputs()[0].name
    print(f"ort    : {ort.__version__}  providers={sess.get_providers()}")

    if cfg.verify:
        tol = cfg.verify_tolerance

        def compare(shape: tuple[int, int, int, int], tag: str) -> float:
            x = np.random.randn(*shape).astype(np.float32)
            with torch.no_grad():
                ref = model(torch.from_numpy(x)).numpy()
            got = sess.run(None, {in_name: x})[0]
            diff = float(np.abs(ref - got).max())
            ok = np.allclose(ref, got, atol=tol, rtol=tol)
            print(
                f"verify {tag:<12}: shape={shape} out={tuple(got.shape)} "
                f"max_abs_diff={diff:.2e} {'OK' if ok else 'FAIL'}"
            )
            if not ok:
                raise AssertionError(f"ONNX 与 PyTorch 输出不一致 ({tag}), max_abs_diff={diff}, tol={tol}")
            return diff

        compare((1, 3, image_size, image_size), "fixed-size")
        if cfg.dynamic:
            compare((1, 3, 384, 512), "dynamic-1")
            compare((2, 3, 333, 501), "dynamic-2")

    if cfg.benchmark:
        # 单张推理耗时（含 ORT 前向，不含图片解码/归一化/后处理）
        x_bench = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
        for _ in range(3):
            sess.run(None, {in_name: x_bench})
        t0 = time.perf_counter()
        n = max(int(cfg.benchmark_runs), 1)
        for _ in range(n):
            sess.run(None, {in_name: x_bench})
        ms = (time.perf_counter() - t0) / n * 1000
        print(f"latency    : ORT {providers[0]} batch=1 {image_size}x{image_size} ≈ {ms:.1f} ms/张 ({n} 次平均)")

    print(
        f"\n注意：输出为 {num_classes} 类 logits（未过 softmax），通道顺序={list(classes.channel_names)}。"
        "部署流程：argmax(logits, dim=1) 得到类别图，再按通道取 paper 前景 mask。"
    )
    print("类别编号与名称的对应关系已保存在 ONNX 同目录的 config/训练存档中，C++ 侧请按存档 classes 映射。")


if __name__ == "__main__":
    main()
