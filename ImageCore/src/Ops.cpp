#include "imgcore/Ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <vector>

namespace imgcore::ops {

	// 3×3 卷积核，行优先存放：k[r*3 + c]。
	using Kernel3 = std::array<float, 9>;

	// Sobel 梯度场。gx/gy 带符号（范围 ±1020）；magnitude = sqrt(gx²+gy²)（最大约 1442）。
	// 三者都用 float 存，不能用 uint8（会截断）。
	struct GradientField {
		int width = 0;
		int height = 0;
		std::vector<float> gx;
		std::vector<float> gy;
		std::vector<float> magnitude;
	};

	namespace {

		// 生成归一化的一维高斯核：k[0..2r]，对应偏移 -r..+r。
		// 半径取 ceil(3*sigma)：超出 3σ 的权重不到 1%，截断误差可忽略。
		std::vector<float> makeGaussianKernel(float sigma, int& radius) {
			radius = std::max(1, static_cast<int>(std::ceil(3.f * sigma)));
			std::vector<float> k(static_cast<size_t>(2 * radius + 1));
			const float inv2s2 = 1.f / (2.f * sigma * sigma);
			float sum = 0.f;
			for (int i = -radius; i <= radius; ++i) {
				const float v = std::exp(-static_cast<float>(i * i) * inv2s2);
				k[static_cast<size_t>(i + radius)] = v;
				sum += v;
			}
			for (float& v : k) v /= sum;  // 归一化，保证亮度不漂移
			return k;
		}

		Kernel3 MakeSobelX() {
			// 行优先：3 行为 [1,2,1] 的纵向平滑，列为 [-1,0,1] 的横向求差
			const float u[3] = { 1.f, 2.f, 1.f };
			const float v[3] = { -1.f, 0.f, 1.f };
			Kernel3 k{};
			for (int i = 0; i < 3; ++i)
				for (int j = 0; j < 3; ++j)
					k[static_cast<size_t>(i * 3 + j)] = u[i] * v[j];
			return k;
		}

		Kernel3 MakeSobelY() {
			// 行优先：行为 [-1,0,1] 的纵向求差，列为 [1,2,1] 的横向平滑
			const float u[3] = { -1.f, 0.f, 1.f };
			const float v[3] = { 1.f, 2.f, 1.f };
			Kernel3 k{};
			for (int i = 0; i < 3; ++i)
				for (int j = 0; j < 3; ++j)
					k[static_cast<size_t>(i * 3 + j)] = u[i] * v[j];
			return k;
		}

		GradientField Sobel(const ImageBuffer& src) {
			GradientField out;
			if (src.empty() || src.format() != PixelFormat::Gray8) return out;

			const int w = src.width();
			const int h = src.height();
			out.width = w;
			out.height = h;

			const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
			out.gx.assign(n, 0.f);
			out.gy.assign(n, 0.f);
			out.magnitude.assign(n, 0.f);

			const Kernel3 kx = MakeSobelX();
			const Kernel3 ky = MakeSobelY();

			for (int y = 0; y < h; ++y) {
				// 边界 clamp：第一行/最后一行复制自己，避免把图外当 0 产生假边缘
				const uint8_t* r0 = src.row(std::max(0, y - 1));
				const uint8_t* r1 = src.row(y);
				const uint8_t* r2 = src.row(std::min(h - 1, y + 1));

				for (int x = 0; x < w; ++x) {
					const int xm = (x > 0) ? x - 1 : 0;
					const int xp = (x + 1 < w) ? x + 1 : w - 1;

					// 3×3 邻域，行优先展开，与核的下标一一对应
					const uint8_t p[9] = {
						r0[xm], r0[x], r0[xp],
						r1[xm], r1[x], r1[xp],
						r2[xm], r2[x], r2[xp],
					};

					float sx = 0.f;
					float sy = 0.f;
					for (int k = 0; k < 9; ++k) {
						const float v = static_cast<float>(p[k]);
						sx += v * kx[static_cast<size_t>(k)];
						sy += v * ky[static_cast<size_t>(k)];
					}

					const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x);
					out.gx[idx] = sx;
					out.gy[idx] = sy;
					out.magnitude[idx] = std::sqrt(sx * sx + sy * sy);
				}
			}
			return out;
		}

		std::vector<float> NMS(const GradientField& grad) {
			if (grad.width <= 0 || grad.height <= 0 || grad.gx.empty() || grad.gy.empty() || grad.magnitude.empty())
				return {};

			std::vector<float> result(grad.height * grad.width);
			for (int i = 0; i < grad.height; i++) {
				size_t row_start_idx = i * grad.width;
				const float* row_gx = grad.gx.data() + row_start_idx;
				const float* row_gy = grad.gy.data() + row_start_idx;
				const float* row_magnitude = grad.magnitude.data() + row_start_idx;
				float* row_result = result.data() + row_start_idx;
				for (int j = 0; j < grad.width; j++) {

					const float gx = row_gx[j];
					const float gy = row_gy[j];
					const float mag = row_magnitude[j];

					const float ax = std::fabs(gx);
					const float ay = std::fabs(gy);

					int dx1, dy1, dx2, dy2;
					if (ay <= 0.414f * ax) { dx1 = -1; dy1 = 0;  dx2 = 1; dy2 = 0; }  // 水平
					else if (ax <= 0.414f * ay) { dx1 = 0;  dy1 = -1; dx2 = 0; dy2 = 1; }  // 垂直
					else if (gx * gy > 0) { dx1 = -1; dy1 = -1; dx2 = 1; dy2 = 1; }  // ↘
					else { dx1 = -1; dy1 = 1;  dx2 = 1; dy2 = -1; }  // ↗

					int n1 = std::clamp(i + dy1, 0, grad.height - 1) * grad.width + std::clamp(j + dx1, 0, grad.width - 1);
					int n2 = std::clamp(i + dy2, 0, grad.height - 1) * grad.width + std::clamp(j + dx2, 0, grad.width - 1);

					row_result[j] = (mag >= grad.magnitude[n1] && mag >= grad.magnitude[n2]) ? mag : 0.f;
				}
			}

			return result;
		}

		ImageBuffer Hysteresis(int width, int height, std::vector<float> thin, float low, float high) {
			if (width <= 0 || height <= 0 || thin.size() < width * height)
				return ImageBuffer();

			ImageBuffer dst(width, height, PixelFormat::Gray8);
			std::vector<uint8_t> state(width * height, 0);
			std::vector<size_t> stack;
			stack.reserve(width);

			for (int y = 0; y < height; ++y) {
				size_t row_idx = static_cast<size_t>(y) * static_cast<size_t>(width);
				for (int x = 0; x < width; ++x) {
					size_t idx = row_idx + x;
					if (thin[idx] >= high) { state[idx] = 2; stack.push_back(idx); }
					else if (thin[idx] >= low) state[idx] = 1;
				}
			}

			while (!stack.empty())
			{
				size_t idx = stack.back();
				stack.pop_back();

				const int px = static_cast<int>(idx % static_cast<size_t>(width));
				const int py = static_cast<int>(idx / static_cast<size_t>(width));

				static constexpr int kDx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
				static constexpr int kDy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

				for (int k = 0; k < 8; ++k) {
					const int nx = px + kDx[k], ny = py + kDy[k];
					if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
					const int q = ny * width + nx;
					if (state[q] == 1) { state[q] = 2; stack.push_back(q); }
				}
			}

			for (int y = 0; y < height; ++y) {
				size_t row_idx = static_cast<size_t>(y) * static_cast<size_t>(width);
				uint8_t* row = dst.row(y);
				for (int x = 0; x < width; ++x) {
					size_t idx = row_idx + x;
					row[x] = state[idx] == 2 ? 255 : 0;
				}
			}

			return dst;
		}

	}  // namespace

	ImageBuffer Gray(const OpInputs& inputs) {
		const ImageBuffer& src = *inputs.at(0);
		if (src.empty()) return {};

		ImageBuffer dst(src.width(), src.height(), PixelFormat::Gray8);
		const int ch = src.channels();

		for (int y = 0; y < src.height(); ++y) {
			const uint8_t* s = src.row(y);
			uint8_t* d = dst.row(y);
			for (int x = 0; x < src.width(); ++x) {
				if (ch >= 3) {
					d[x] = static_cast<uint8_t>((77 * s[0] + 150 * s[1] + 29 * s[2]) >> 8);
				}
				else {
					d[x] = s[0];
				}
				s += ch;
			}
		}
		return dst;
	}

	ImageBuffer Downsample2x(const OpInputs& inputs) {
		const ImageBuffer& src = *inputs.at(0);
		if (src.empty()) return {};

		const int w = src.width() / 2;
		const int h = src.height() / 2;
		if (w <= 0 || h <= 0) return {};

		ImageBuffer dst(w, h, src.format());
		const int ch = src.channels();

		for (int y = 0; y < h; ++y) {
			const uint8_t* r0 = src.row(2 * y);
			const uint8_t* r1 = src.row(2 * y + 1);
			uint8_t* d = dst.row(y);
			for (int x = 0; x < w; ++x) {
				for (int c = 0; c < ch; ++c) {
					const int sum = r0[2 * x * ch + c] + r0[(2 * x + 1) * ch + c] +
						r1[2 * x * ch + c] + r1[(2 * x + 1) * ch + c];
					d[x * ch + c] = static_cast<uint8_t>((sum + 2) >> 2);
				}
			}
		}
		return dst;
	}

	ImageBuffer GaussianBlur(const OpInputs& inputs, float sigma) {
		const ImageBuffer& src = *inputs.at(0);
		if (src.empty()) return {};
		if (sigma <= 0.f) return src.clone();

		int r = 0;
		const std::vector<float> kernel = makeGaussianKernel(sigma, r);

		const int w = src.width();
		const int h = src.height();
		const int ch = src.channels();
		const size_t rowFloats = static_cast<size_t>(w) * static_cast<size_t>(ch);

		// 横向 pass：src(uint8) → tmp(float)。中间结果用 float，
		// 否则二次取整会累积误差、亮暗边缘处尤其明显。
		//
		// 为了内层不再逐点做边界 clamp：先把当前行左右各复制 r 个边缘像素，
		// 得到一条长度为 w+2r 的 padded 行。输出第 x 列、第 i 个 tap 时，
		// 直接取 padded[x + i + r] 即可，永远不会越界。
		//
		// 循环顺序：tap 在外层、x 在内层，每个 tap 把整行乘加累加到 tmp，
		// 各输出像素的累加互不依赖，便于编译器自动向量化。
		std::vector<float> tmp(static_cast<size_t>(h) * rowFloats, 0.f);
		const int padW = w + 2 * r;
		std::vector<uint8_t> padded(static_cast<size_t>(padW) * static_cast<size_t>(ch));
		const size_t rowBytes = static_cast<size_t>(w) * static_cast<size_t>(ch);
		for (int y = 0; y < h; ++y) {
			const uint8_t* s = src.row(y);

			// 中间原样拷贝；左边 r 个像素全部复制首像素，右边 r 个全部复制尾像素
			std::memcpy(padded.data() + static_cast<size_t>(r) * static_cast<size_t>(ch), s, rowBytes);
			for (int x = 0; x < r; ++x) {
				for (int c = 0; c < ch; ++c) {
					padded[static_cast<size_t>(x) * static_cast<size_t>(ch) + c] = s[c];
					padded[static_cast<size_t>(r + w + x) * static_cast<size_t>(ch) + c] =
						s[static_cast<size_t>(w - 1) * static_cast<size_t>(ch) + c];
				}
			}

			float* t = tmp.data() + static_cast<size_t>(y) * rowFloats;
			for (int i = -r; i <= r; ++i) {
				const float k = kernel[static_cast<size_t>(i + r)];
				// x=0 时对应的源位置；之后第 x 个输出像素取 sp[x*ch + c]
				const uint8_t* sp = padded.data() + static_cast<size_t>(r + i) * static_cast<size_t>(ch);
				for (int x = 0; x < w; ++x) {
					float* tp = t + static_cast<size_t>(x) * static_cast<size_t>(ch);
					const uint8_t* px = sp + static_cast<size_t>(x) * static_cast<size_t>(ch);
					for (int c = 0; c < ch; ++c)
						tp[c] += k * static_cast<float>(px[c]);
				}
			}
		}

		// 纵向 pass：tmp(float) → dst(uint8)，round + clamp 回 [0,255]。
		// 同样 tap 在外层：每个 tap 顺序读一整行 tmp，累加进整行 accRow。
		ImageBuffer dst(w, h, src.format());
		std::vector<float> accRow(rowFloats, 0.f);
		for (int y = 0; y < h; ++y) {
			std::fill(accRow.begin(), accRow.end(), 0.f);
			for (int i = -r; i <= r; ++i) {
				const float k = kernel[static_cast<size_t>(i + r)];
				const int sy = std::clamp(y + i, 0, h - 1);
				const float* row = tmp.data() + static_cast<size_t>(sy) * rowFloats;
				for (size_t j = 0; j < rowFloats; ++j)
					accRow[j] += k * row[j];
			}
			uint8_t* d = dst.row(y);
			for (size_t j = 0; j < rowFloats; ++j) {
				const int v = static_cast<int>(std::lround(accRow[j]));
				d[j] = static_cast<uint8_t>(std::clamp(v, 0, 255));
			}
		}
		return dst;
	}

	ImageBuffer SobelMagnitude(const OpInputs& inputs, float gain) {
		const ImageBuffer& src = *inputs.at(0);
		const GradientField g = Sobel(src);
		if (g.width <= 0 || g.height <= 0) return {};

		ImageBuffer dst(g.width, g.height, PixelFormat::Gray8);
		for (int y = 0; y < g.height; ++y) {
			uint8_t* d = dst.row(y);
			const float* m = g.magnitude.data() + static_cast<size_t>(y) * static_cast<size_t>(g.width);
			for (int x = 0; x < g.width; ++x) {
				const int v = static_cast<int>(std::lround(m[x] * gain));
				d[x] = static_cast<uint8_t>(std::clamp(v, 0, 255));
			}
		}
		return dst;
	}

	ImageBuffer Canny(const OpInputs& inputs, float low = 50.f, float high = 150.f)
	{
		const ImageBuffer& src = *inputs.at(0);
		const GradientField g = Sobel(src);
		if (g.width <= 0 || g.height <= 0)
			return {};

		std::vector<float> thin = NMS(g);
		return Hysteresis(g.width, g.height, thin, low, high);
	}


}  // namespace imgcore::ops
