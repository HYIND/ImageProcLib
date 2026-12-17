"""MobileNetV3-Small 编码器 + 标准 U-Net 解码器。

由 segmentation_models_pytorch (smp) 组装：
- 编码器: timm 的 mobilenetv3_small_100（ImageNet 预训练权重）
- 解码器: smp 的标准 UnetDecoder（跳过连接 concat + 双线性上采样）
- 输出头: 1×1 卷积，输出 C 通道 logits（未经过 softmax/sigmoid），C 默认由 ClassConfig 推导

注意: smp.Unet 默认不做激活，训练时多类用 CrossEntropyLoss（内部做 log_softmax），
推理时对通道维 argmax。
"""

from __future__ import annotations

import segmentation_models_pytorch as smp

from config import CLASS_CONFIG

ENCODER_NAME = "timm-mobilenetv3_small_100"


def build_model(
    pretrained: bool = True,
    in_channels: int = 3,
    classes: int | None = None,
) -> smp.Unet:
    """构建 MobileNetV3-Small-UNet。

    Args:
        pretrained: True 时加载 ImageNet 预训练编码器权重。
        in_channels: 输入通道数，RGB 为 3。
        classes: 输出通道数；None 时取 ClassConfig.num_classes（默认 2 类：background/paper）。
    """
    if classes is None:
        classes = CLASS_CONFIG.num_classes
    return smp.Unet(
        encoder_name=ENCODER_NAME,
        # timm 编码器要求传 True/None（具体预训练权重由 encoder_name 决定，这里默认 lamb_in1k）
        encoder_weights=True if pretrained else None,
        in_channels=in_channels,
        classes=classes,
    )


if __name__ == "__main__":
    import torch

    model = build_model(pretrained=True)
    model.eval()

    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for p in model.encoder.parameters())
    print(f"total params : {total / 1e6:.2f}M")
    print(f"encoder params: {enc / 1e6:.2f}M")
    print("encoder type :", type(model.encoder).__name__)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    x = torch.randn(2, 3, 512, 512, device=device)
    with torch.no_grad():
        y = model(x)
    print(f"device: {device}, input: {tuple(x.shape)} -> output: {tuple(y.shape)} ({y.dtype})")
    assert y.shape == (2, CLASS_CONFIG.num_classes, 512, 512), y.shape
    # logits 范围不受限；确认输出不是概率
    print(f"output min/max: {y.min().item():.3f} / {y.max().item():.3f}")
