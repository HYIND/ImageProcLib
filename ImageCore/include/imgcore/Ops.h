#pragma once

#include <array>
#include <vector>

#include "imgcore/ImageBuffer.h"

namespace imgcore::ops {

	using OpInputs = std::vector<const ImageBuffer*>;

	// RGB8/RGBA8 → Gray8（BT.601 整数近似）
	ImageBuffer Gray(const OpInputs& inputs);

	// 2x 降采样（box filter，宽高各取 1/2）
	ImageBuffer Downsample2x(const OpInputs& inputs);

	// 可分离高斯模糊（任意格式，输出同格式）。
	// sigma 为高斯标准差（像素）；sigma <= 0 时直接返回输入拷贝。
	// 核半径 r = ceil(3*sigma)，归一化后先横向再纵向各卷一遍。
	ImageBuffer GaussianBlur(const OpInputs& inputs, float sigma = 1.4f);

	// 梯度幅值可视化（Gray8 输出）：dst = clamp(M * gain, 0, 255)。
	ImageBuffer SobelMagnitude(const OpInputs& inputs, float gain = 1.f);

	ImageBuffer Canny(const OpInputs& inputs, float low, float high);

}  // namespace imgcore::ops
