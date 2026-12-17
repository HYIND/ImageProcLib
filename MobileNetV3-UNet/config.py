"""配置文件：类别定义（ClassConfig）、训练（TrainConfig）、ONNX 导出（ExportConfig）、评估（EvalConfig）。

优先级：命令行参数 > 本文件里的默认值。
- 想改默认参数：直接改下面 dataclass 的字段默认值；
- 临时试某组参数：用命令行覆盖，例如
    python train.py --epochs-stage2 10 --lr-finetune 1e-4 --batch-size 4
    python export_onnx.py --no-dynamic --output onnx/static.onnx --providers cpu

不属于“参数”的东西（如 train.py 的 --overfit-one-batch、--resume 这种切换运行流程的开关）
不放在这里，只保留在各脚本的 argparse 里。

类别定义统一放在 ClassConfig：
- classes 是 {语义类别 id: 名称}，默认 0=background, 1=paper（RWMD 所有非零实例 mask 都算 paper，不区分主/次文档）；
- 模型输出通道数由 ClassConfig.num_classes 推导（= len(classes)），不再单独维护；
- 语义 id 允许跳号，ClassConfig 会按 id 升序把类别压缩映射到连续通道 0..C-1
  （模型/损失/评估只看到连续通道，字典负责可视化、日志和部署时的语义解释）。
"""

from dataclasses import dataclass, field


# 语义类别 id -> 名称。需要增删类别时改这里即可（背景 0 必须存在，名称需唯一）。
DEFAULT_CLASSES: dict[int, str] = {
    0: "background",
    1: "paper",
}


@dataclass(frozen=True)
class ClassConfig:
    """类别定义（语义 id -> 名称）及“语义 id <-> 模型通道”的映射。

    语义 id 可以跳号（例如 {0: "background", 2: "paper"}）：
    模型输出头只需要 len(classes) 个通道，按 id 升序一一对应 0..C-1，
    跳过/未定义的编号不会占用通道，也就不会出现“空通道没人训练”的问题。
    """

    classes: dict[int, str] = field(default_factory=lambda: dict(DEFAULT_CLASSES))

    def __post_init__(self) -> None:
        if not isinstance(self.classes, dict) or not self.classes:
            raise ValueError("ClassConfig.classes 必须是非空 dict[int, str]")
        normalized: dict[int, str] = {}
        seen_names: set[str] = set()
        for cid, name in self.classes.items():
            if isinstance(cid, bool) or not isinstance(cid, int) or cid < 0:
                raise TypeError(f"类别 id 必须是非负整数，收到 {cid!r}")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"类别 {cid} 的名称必须是非空字符串，收到 {name!r}")
            name = name.strip()
            if cid in normalized:
                raise ValueError(f"重复的类别 id: {cid}")
            if name in seen_names:
                raise ValueError(f"重复的类别名称: {name!r}（名称需唯一，便于日志/可视化引用）")
            normalized[cid] = name
            seen_names.add(name)
        if 0 not in normalized:
            raise ValueError("类别 id 必须包含 0（background）")
        # 固定按语义 id 升序存放，保证 ids / 通道顺序稳定可复现
        object.__setattr__(self, "classes", dict(sorted(normalized.items())))

    @property
    def ids(self) -> tuple[int, ...]:
        """按升序排列的语义类别 id。"""
        return tuple(self.classes.keys())

    @property
    def num_classes(self) -> int:
        """模型输出通道数 = 已定义类别数（含背景），由字典长度推导，不单独存储。"""
        return len(self.classes)

    @property
    def channel_names(self) -> tuple[str, ...]:
        """按通道顺序排列的类别名：channel c 对应 ids[c]。"""
        return tuple(self.classes[cid] for cid in self.ids)

    @property
    def id_to_channel(self) -> dict[int, int]:
        """语义 id -> 模型通道索引（升序压缩映射）。"""
        return {cid: ch for ch, cid in enumerate(self.ids)}

    @property
    def channel_to_id(self) -> dict[int, int]:
        """模型通道索引 -> 语义 id。"""
        return {ch: cid for ch, cid in enumerate(self.ids)}

    def has_name(self, name: str) -> bool:
        return name in self.classes.values()

    def id_of_name(self, name: str) -> int:
        for cid, n in self.classes.items():
            if n == name:
                return cid
        raise KeyError(f"类别名 {name!r} 未定义；现有类别: {self.classes}")

    def channel_of_name(self, name: str) -> int:
        return self.id_to_channel[self.id_of_name(name)]

    def name_of_channel(self, ch: int) -> str:
        return self.classes[self.ids[ch]]


# 全局默认类别配置（2 类语义：背景 / 纸张前景）
CLASS_CONFIG = ClassConfig()


@dataclass
class TrainConfig:
    # ---------- 类别 ----------
    # {语义 id: 名称}；模型通道数与标签映射都从它推导（见 TrainConfig.class_config）
    classes: dict[int, str] = field(default_factory=lambda: dict(CLASS_CONFIG.classes))

    # ---------- 数据 ----------
    image_size: int = 768
    batch_size: int = 12
    num_workers: int = 4       # 训练集 DataLoader 的 worker 数
    val_num_workers: int = 2   # 验证集 DataLoader 的 worker 数
    persistent_workers: bool = True

    # ---------- 在线数据增强（只在训练集生效，val/test 不变） ----------
    # 每个变换按概率独立触发；几何变换对 image(双线性) 和 mask(最近邻) 使用同一组参数
    augment: bool = True
    aug_hflip_p: float = 0.5    # 水平翻转概率
    aug_vflip_p: float = 0.5    # 垂直翻转概率
    aug_rot90_p: float = 0.5    # 随机旋转 90/180/270 度的概率
    aug_affine_p: float = 0.5   # 小角度旋转(±10°) + 缩放(0.9~1.1) + 平移(±5%) 的概率
    aug_color_p: float = 0.7    # 亮度/对比度/饱和度/色相抖动概率

    # ---------- 阶段 1：冻结编码器，只训解码器 ----------
    epochs_stage1: int = 6
    lr_head: float = 2e-3

    # ---------- 阶段 2：解冻编码器，全量微调 ----------
    epochs_stage2: int = 30
    lr_finetune: float = 4e-4
    weight_decay: float = 1e-4

    # ---------- 损失与评估 ----------
    ce_weight: float = 1.0      # 多类 CrossEntropy 权重
    dice_weight: float = 1.0    # 逐类 soft Dice 权重
    # CE 的按类别权重，键是 ClassConfig 里的类别名，未列出的类别默认 1.0；None 表示等权
    # 例: {"background": 0.5, "paper": 1.0}
    # 只作用于训练损失的 CE 项，不改变评估时的 argmax 指标
    class_weight: dict[str, float] = field(
        default_factory = lambda: {"background": 0.5, "paper": 1.0}
    )

    # ---------- 早停（只作用于 stage2；按 val_dice 判断） ----------
    early_stop: bool = True
    early_stop_patience: int = 8      # 连续多少轮没有显著提升就停
    early_stop_min_delta: float = 0.002  # 提升必须超过该值才算“变好”

    # ---------- 运行环境（也可被命令行覆盖） ----------
    device: str = "auto"  # "auto" / "cuda" / "cpu"
    amp: bool = True
    seed: int = 42
    ckpt_dir: str = "checkpoints_2class"
    log_dir: str = "log"  # 日志目录，日志文件名按日期生成：<log_dir>/YYYY-MM-DD.log
    save_every_epoch: bool = True  # 每个 epoch 额外存一份权重到 <ckpt_dir>/epochs/

    @property
    def class_config(self) -> ClassConfig:
        return ClassConfig(dict(self.classes))


# train.py 启动时拷贝这份默认配置，再用命令行参数覆盖
TRAIN_CONFIG = TrainConfig()


@dataclass
class ExportConfig:
    """export_onnx.py 的默认配置，同样可被命令行覆盖。"""

    # ---------- 输入 / 输出 ----------
    ckpt: str = "checkpoints_2class/best.pt"   # 训练存档 .pt（只取其中的 model 权重）
    output: str = "onnx/doc_unet.onnx"   # 输出 ONNX 路径
    # ---------- 导出选项 ----------
    image_size: int | None = None        # 导出用的输入边长；None 表示沿用存档 config 里的 image_size
    opset: int = 17                      # ONNX opset 版本
    dynamic: bool = True                 # True: 动态 batch/H/W；False: 固定 1×3×S×S
    # ---------- 导出后验证 ----------
    verify: bool = True                  # 用 onnxruntime 做数值对齐校验
    verify_tolerance: float = 1e-3       # 对齐判定阈值（atol=rtol）
    benchmark: bool = True               # 测 ORT 单张推理耗时
    benchmark_runs: int = 10             # 计时重复次数
    providers: str = "auto"              # "auto"（CUDA 优先）/ "cpu" / "cuda"


# export_onnx.py 启动时拷贝这份默认配置，再用命令行参数覆盖
EXPORT_CONFIG = ExportConfig()


@dataclass
class EvalConfig:
    """eval_model.py（模型层 / 分割指标评估）的默认配置，同样可被命令行覆盖。"""

    # ---------- 输入 ----------
    ckpt: str = "checkpoints_2class/best.pt"      # 要评估的存档 .pt（只取其中的 model 权重）
    split: str = "all"                     # val / test / all（默认 all：依次评估 val 和 test）
    manifest: str = "data/manifest.jsonl"
    image_size: int | None = None          # None -> 沿用存档 config 里的 image_size（兜底 512）
    # ---------- 运行环境 ----------
    batch_size: int = 12
    num_workers: int = 4
    device: str = "auto"
    amp: bool = True
    output_dir: str = "eval"               # 输出到 <output_dir>/eval_<时间戳>/{val,test}/{metrics.json,per_image.csv,...}
    # ---------- 可视化与低准确性样本 ----------
    visualize: bool = True                 # 输出四宫格对比图：predict/ 下全部，低准确性另存 low_precision/
    low_paper_iou_threshold: float = 0.7   # paper(前景) IoU 低于此值判为低准确性
    high_fp_area_frac: float = 0.01        # 误检统计：GT 不含某类时，该类误检面积占整图 >= 此值记入 high_fp
    # 综合加权分权重（按类别名；只对当前图 GT 中存在的前景类按其权重加权平均）
    # 用于生成 weighted_* 指标和后续选模；不与训练损失的 class_weight 共用
    # 二类时前景只有 paper，weighted_* 与宏平均等价
    score_weights: dict[str, float] = field(
        default_factory=lambda: {"paper": 1.0}
    )


# eval_model.py 启动时拷贝这份默认配置，再用命令行参数覆盖
EVAL_CONFIG = EvalConfig()


@dataclass
class SystemEvalConfig:
    """eval_system.py（系统层评估：模型 mask -> 四边形后处理 -> 与 GT 角点/四边形比较）的默认配置。"""

    # ---------- 输入 ----------
    ckpt: str = "checkpoints_2class/best.pt"
    split: str = "all"                     # val / test / all
    manifest: str = "data/manifest.jsonl"
    image_size: int | None = None          # None -> 沿用存档 config 里的 image_size（兜底 512）
    # ---------- 运行环境 ----------
    batch_size: int = 12
    num_workers: int = 4
    device: str = "auto"
    amp: bool = True
    output_dir: str = "eval_system"        # 输出到 <output_dir>/eval_<时间戳>/{val,test}/
    # ---------- 可视化与低准确性样本 ----------
    visualize: bool = True
    low_quad_iou_threshold: float = 0.5    # 四边形 IoU 低于此值（或检测无效）判为低准确性

    # ---------- mask 后处理（对应 C++ Scanner.cpp 的 detectQuad / validateQuad / orderCorners） ----------
    # 连通域/轮廓/凸包/DP 化简用 OpenCV；校验与评分规则与 C++ 保持一致
    component_min_area_px: int = 1000      # 轮廓面积阈值（C++ 在降采样图上用 1000）
    component_min_span_px: int = 12        # 连通域包围盒最小边长（C++ span < 12 丢弃）
    min_edge_len: float = 15.0             # 四边形最短边（C++ validateQuad）
    max_edge_ratio: float = 8.0            # 最长边 / 最短边上限
    min_area_frac: float = 0.02            # 四边形面积占整图下限
    max_area_frac: float = 0.95            # 四边形面积占整图上限
    min_angle_deg: float = 20.0            # 内角下限
    max_angle_deg: float = 160.0           # 内角上限
    min_confidence: float = 0.7            # quadArea / hullArea 置信度门槛（C++ kMinConfidence）
    approx_eps_start: float = 2.0          # DP 化简初始 eps（C++ approxQuad）
    approx_eps_grow: float = 1.5           # 每次未得到 4 点时 eps 放大倍数
    # C++ 在 2x 降采样的 Canny 边缘图上最多重试 8 次；mask 在原图分辨率的轮廓凸包
    # 常有 5~6 个极值点，8 次时 eps 最大约 34，容易停在 5 点报 approx_failed，
    # 所以默认放宽到 12 次（eps 最大约 173），可通过 --approx-max-iters 调回 8。
    approx_max_iters: int = 12
    # ---------- 角点误差 PCK 阈值 ----------
    pck_px: tuple[int, ...] = (5, 10)              # 角点误差 < k 像素
    pck_diag_frac: tuple[float, ...] = (0.01, 0.02)  # 角点误差 < k * 图像对角线


# eval_system.py 启动时拷贝这份默认配置，再用命令行参数覆盖
SYSTEM_EVAL_CONFIG = SystemEvalConfig()
