# ImageProcLib

端到端文档扫描与增强系统：从摄像头实时取帧，自动定位纸张并完成透视矫正与文档增强（去阴影 / 灰度 / 二值化），输出可直接保存的扫描件。

核心检测采用 **MobileNetV3-Small + UNet** 分类语义分割模型，经 ONNX Runtime 部署，支持模型不可用情况下回退传统图像处理提取流程。



## 功能

![](https://github.com/HYIND/ImageProcLib/blob/master/Screenshot/image1.png?raw=true)
![](https://github.com/HYIND/ImageProcLib/blob/master/Screenshot/image2.png?raw=true)
![](https://github.com/HYIND/ImageProcLib/blob/master/Screenshot/image3.png?raw=true)

- **实时预览与自动检测**：摄像头画面中自动定位纸张的四个角，四角顺序固定为左上、右上、右下、左下
- **手动干预**：`Freeze` 冻结画面后可拖动角点微调，`Auto Detect` 放弃手动修改恢复自动检测
- **透视矫正**：按当前四边形把纸张拉正为矩形
- **文档增强**（`Capture` 预览窗口内，固定顺序执行）：阴影去除 → 灰度 → 二值化，可任意组合
- **调试视图**：Camera / Edge / Components / Hull / Quad 逐层查看检测中间结果
- **耗时面板**：按节点显示每次检测各阶段耗时
- **结果保存**：预览确认后保存为 PNG 到可执行文件旁的 `captures/` 目录

## 处理流程

```
detect():
  RGB 帧 → 降采样 → MobileNetV3-Small-UNet (ONNX) → 二分类 mask (0=background, 1=paper)
         → mask 边缘 → 连通域筛选 → 凸包 → approxPolyDP 拟合四边形
         → 多候选校验与评分 → 最优 Quad（全分辨率坐标）

correct():     按 Quad 做透视变换，矫正为文档图

postprocess(): 阴影去除（可选） → 灰度 → Otsu 二值化
```

模型输出为未激活的 logits `(N, 2, H, W)`，取 `argmax(dim=1)` 后 `== 1` 即纸张前景。输入约定：NCHW float32、RGB、像素 `/255`、ImageNet 均值方差归一化，导出为动态 batch/H/W，可接受任意输入尺寸。

ONNX Runtime 会话在初始化时按 **CUDA → CPU** 自动回退：CUDA 运行库缺失或运行期推理失败时自动重建 CPU 会话，不会导致程序无法使用；`OnnxModel::usingCuda()` 可查询当前是否走 GPU。

## 目录结构

```
ImageProcLib/
├─ ImageCore/                 # 静态库：图像核心
│  ├─ include/imgcore/        # 图像缓冲、处理管线、ONNX 推理、四边形检测与文档增强
│  └─ src/
├─ WinApp/                    # Windows 桌面前端（WinApp.exe / WinApp_d.exe）
│  ├─ mainwindow.*            # 主窗口、相机采集、预览调度、调试视图、耗时面板
│  ├─ detectworker.*          # 检测线程：取最新帧按最小间隔执行 detect，结果跨线程回传
│  ├─ capturedialog.*         # 矫正/增强预览与保存
│  └─ videowidget.*           # 视频显示与角点拖动
├─ MobileNetV3-UNet/          # PyTorch 训练 / 评估 / ONNX 导出脚本
│  ├─ models/unet.py          # MobileNetV3-Small 编码器 + UNet 解码器
│  ├─ datasets/rwmd.py        # RWMD-Extended 数据集 → data/manifest.jsonl
│  ├─ train.py                # 两阶段训练（冻结编码器 → 全量微调）
│  ├─ eval_model.py           # 分割指标评估（Dice / IoU 等）
│  ├─ eval_system.py          # 系统级评估（含四边形后处理与角点误差）
│  ├─ export_onnx.py          # 导出 ONNX 并做数值对齐校验与耗时测试
│  └─ config.py               # 类别、训练、导出、评估的默认参数
├─ ThirdParty/                # 头文件/源码依赖：Eigen、stb、onnxruntime、opencv2
├─ bin/                       # 运行目录（已被 .gitignore 忽略）
├─ libs/                      # 预编译库与构建产物（已被 .gitignore 忽略）
├─ CMakeLists.txt
└─ CMakePresets.json          # 配置/构建预设（vs2026-x64）
```

## 环境与依赖

| 依赖           | 版本 / 说明                                                       |
| ------------ | ------------------------------------------------------------- |
| 系统           | Windows 10/11 x64                                             |
| 编译器          | Visual Studio 2026（MSVC，含 CMake 组件）                           |
| CMake        | ≥ 3.21                                                        |
| Qt           | 6.9.1 `msvc2022_64`（Widgets、Multimedia）                       |
| ONNX Runtime | 1.32.0 Windows x64 GPU（CUDA 13）版 C++ 库                        |
| OpenCV       | 4.14.0 Windows 预编译版（`opencv_world4140` / `opencv_world4140d`） |
| Eigen / stb  | header-only，已在 `ThirdParty/`                                  |

> 仓库只提交源码与第三方头文件；`bin/`、`libs/`、`build/`、模型权重与训练数据已被 `.gitignore` 忽略，需按下节自行准备。

- 程序运行时从 **exe 所在目录** 读取模型 `model/doc_unet.onnx`。

## 构建与运行

1. 设置环境变量 `QT_DIR` 指向 Qt 目录（只需设置一次，设置后重启终端或 Visual Studio）：
   ```powershell
   setx QT_DIR "E:\Qt\6.9.1\msvc2022_64"
   ```
2. 在项目根目录配置并构建（`CMakePresets.json` 中的 `CMAKE_PREFIX_PATH` 读取 `$env{QT_DIR}`）：
   ```powershell
   cmake --preset vs2026-x64
   cmake --build --preset release
   ```
   也可用 Visual Studio 直接「打开文件夹」，选择 `vs2026-x64` 预设。  
   Debug 构建会把产物加上 `_d` 后缀（`WinApp_d.exe`、`ImageCore_d.lib`），Debug 链接 `opencv_world4140d.lib`，Release 链接 `opencv_world4140.lib`。
3. 将模型放到 `bin/model/doc_unet.onnx`，运行：
   ```powershell
   .\bin\WinApp.exe
   ```
   Qt 运行时与插件由 `windeployqt` 在构建后自动部署到 `bin/`。

> 预设里的生成器默认为 `Visual Studio 18 2026`（VS 2026）。若使用其他 VS 版本，可在命令行自行指定：
>
> ```powershell
> cmake -B build/vs2022 -G "Visual Studio 17 2022" -A x64 -DCMAKE_PREFIX_PATH="$env:QT_DIR"
> ```

## 模型训练与导出

该模型基于rwmd_extended公开数据集训练，在 `MobileNetV3-UNet/` 下进行（Python 3，CUDA 版 PyTorch，`requirements.txt` 使用 cu132 源）：

```powershell
cd MobileNetV3-UNet
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt

# 1) 准备数据：RWMD-Extended 解压到 download/rwmd_extended，生成清单
python -m datasets.rwmd

# 2) 训练（默认两阶段：冻结编码器 6 轮 + 全量微调 30 轮，参数见 config.py）
python train.py

# 3) 导出 ONNX（默认 checkpoints_2class/best.pt -> onnx/doc_unet.onnx，自动做数值对齐校验）
python export_onnx.py

# 4) 部署
copy onnx\doc_unet.onnx ..\bin\model\doc_unet.onnx
```

其他评估脚本：`eval_model.py`（分割指标）、`eval_system.py`（mask → 四边形后处理 → 与标注角点比较）。所有默认参数集中在 `config.py`，命令行参数优先级最高。

## 已知限制

- 四边形拟合依赖 `approxPolyDP` + 凸包 + 校验评分，属于启发式；对遮挡、强透视、低对比度场景可能失效，尚未接入独立分割模型或更强拟合。
- 训练数据为单类前景二分类（background / paper），未区分多张纸实例。

