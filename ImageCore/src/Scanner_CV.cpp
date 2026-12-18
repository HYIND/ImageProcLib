#include "imgcore/Scanner_CV.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Core>
#include <Eigen/LU>
#include <opencv2/opencv.hpp>

namespace imgcore {

	namespace {

		using Clock = std::chrono::steady_clock;

		double elapsedMs(Clock::time_point t0) {
			return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
		}

		// ---------------------------------------------------------------------
		// ImageBuffer <-> cv::Mat 互转
		// ---------------------------------------------------------------------

		// 零拷贝视图：不复制像素，直接拿 ImageBuffer 的指针和 stride 构造 cv::Mat。
		// 注意：返回的 Mat 不拥有内存，生命周期不能超过传入的 ImageBuffer，
		//       且 const 版本仍可通过 Mat 写入（OpenCV 没有 const Mat 的写保护），
		//       只读场景别对返回值做修改。
		cv::Mat viewOf(const ImageBuffer& ib) {
			CV_Assert(!ib.empty());
			int type = CV_8UC1;
			switch (ib.format()) {
			case PixelFormat::Gray8: type = CV_8UC1; break;
			case PixelFormat::RGB8:  type = CV_8UC3; break;
			case PixelFormat::RGBA8: type = CV_8UC4; break;
			}
			return cv::Mat(ib.height(), ib.width(), type, const_cast<uint8_t*>(ib.data()), ib.stride());
		}

		// 三点形式：向量 OA 和 OB 的叉积
		long long cross(const cv::Point& o, const cv::Point& a, const cv::Point& b) {
			const long long ax = static_cast<long long>(a.x - o.x);
			const long long ay = static_cast<long long>(a.y - o.y);
			const long long bx = static_cast<long long>(b.x - o.x);
			const long long by = static_cast<long long>(b.y - o.y);
			return ax * by - ay * bx;
		}

		// HSV (h:0~359, s/v:0~255) → RGB，用于调试图按连通块分配色相（与原 Scanner.cpp 一致）。
		void hsvToRgb(int h, int s, int v, uint8_t& r, uint8_t& g, uint8_t& b) {
			h = ((h % 360) + 360) % 360;
			const int c = v * s / 255;
			const int hp = h / 60;
			const int x = c * (60 - std::abs(h % 120 - 60)) / 60;
			const int m = v - c;
			int rr = 0, gg = 0, bb = 0;
			switch (hp) {
			case 0: rr = c; gg = x; break;
			case 1: rr = x; gg = c; break;
			case 2: gg = c; bb = x; break;
			case 3: gg = x; bb = c; break;
			case 4: rr = x; bb = c; break;
			default: rr = c; bb = x; break;
			}
			r = static_cast<uint8_t>(rr + m);
			g = static_cast<uint8_t>(gg + m);
			b = static_cast<uint8_t>(bb + m);
		}

		// 深拷贝 cv::Mat -> 新建 ImageBuffer（按行拷贝，兼容双方不同的行对齐）。
		ImageBuffer copyToImageBuffer(const cv::Mat& m) {
			if (m.empty()) return {};
			PixelFormat fmt = PixelFormat::Gray8;
			if (m.type() == CV_8UC1) fmt = PixelFormat::Gray8;
			else if (m.type() == CV_8UC3) fmt = PixelFormat::RGB8;
			else if (m.type() == CV_8UC4) fmt = PixelFormat::RGBA8;
			else return {};

			ImageBuffer out(m.cols, m.rows, fmt);
			if (out.empty()) return {};
			for (int y = 0; y < m.rows; ++y) {
				std::memcpy(out.row(y), m.ptr<uint8_t>(y), static_cast<size_t>(m.cols) * m.channels());
			}
			return out;
		}

		cv::Mat makeMaskBoundary(const cv::Mat& mask) {
			CV_Assert(mask.type() == CV_8UC1);
			cv::Mat bin;
			cv::threshold(mask, bin, 127, 255, cv::THRESH_BINARY);

			cv::Mat eroded;
			cv::Mat kernel = cv::getStructuringElement(cv::MORPH_CROSS, cv::Size(3, 3));
			cv::erode(bin, eroded, kernel, cv::Point(-1, -1), 1, cv::BORDER_CONSTANT, cv::Scalar(0));   // 图像外当背景 → 贴图像边的前景算轮廓

			cv::Mat boundary;
			cv::subtract(bin, eroded, boundary);

			return boundary;
		}

		std::vector<cv::Point> approxQuad(const std::vector<cv::Point>& hull, int& iteration) {
			double eps = 2.0;
			std::vector<cv::Point> quad;

			for (iteration = 0; iteration < 8; ++iteration) {
				cv::approxPolyDP(hull, quad, eps, true);

				if (quad.size() == 4) return quad;   // 成功
				if (quad.size() < 4) break;          // eps 太大，角都削没了，没救
				eps *= 1.5;                          // 点还太多，放宽重试
			}
			return quad;   // 不是 4 个点，调用方校验会淘汰
		}

		// 按质心极角顺时针排序，并循环移位到 x+y 最小的点（TL），输出 TL, TR, BR, BL
		std::array<cv::Point, 4> orderCorners(const std::vector<cv::Point>& quad) {
			std::array<cv::Point, 4> pts{};
			for (int i = 0; i < 4; ++i) pts[static_cast<size_t>(i)] = quad[static_cast<size_t>(i)];

			double cx = 0.0, cy = 0.0;
			for (const cv::Point& p : pts) {
				cx += p.x;
				cy += p.y;
			}
			cx /= 4.0;
			cy /= 4.0;

			std::sort(pts.begin(), pts.end(), [cx, cy](const cv::Point& a, const cv::Point& b) {
				const double aa = std::atan2(static_cast<double>(a.y) - cy, static_cast<double>(a.x) - cx);
				const double ab = std::atan2(static_cast<double>(b.y) - cy, static_cast<double>(b.x) - cx);
				return aa < ab;
				});

			int tl = 0;
			for (int i = 1; i < 4; ++i) {
				const int sa = pts[static_cast<size_t>(i)].x + pts[static_cast<size_t>(i)].y;
				const int sb = pts[static_cast<size_t>(tl)].x + pts[static_cast<size_t>(tl)].y;
				if (sa < sb) tl = i;
			}

			std::array<cv::Point, 4> out{};
			for (int i = 0; i < 4; ++i) {
				out[static_cast<size_t>(i)] = pts[static_cast<size_t>((tl + i) % 4)];
			}
			return out;
		}

		bool validateQuad(const std::vector<cv::Point>& quad, int w, int h) {
			if (quad.size() != 4) return false;

			// 1) 凸性：四个连续三点的叉积同号且不为 0
			int sign = 0;
			for (int i = 0; i < 4; ++i) {
				const long long cr = cross(quad[static_cast<size_t>(i)],
					quad[static_cast<size_t>((i + 1) % 4)],
					quad[static_cast<size_t>((i + 2) % 4)]);
				if (cr == 0) return false;                    // 三点共线，退化
				const int s = cr > 0 ? 1 : -1;
				if (sign == 0) sign = s;
				else if (s != sign) return false;             // 出现凹角
			}

			// 2) 边长：每条边不能太短，长短边比例不能太悬殊
			double minLen = 1e30;
			double maxLen = 0.0;
			for (int i = 0; i < 4; ++i) {
				const double len = cv::norm(quad[(i + 1) % 4] - quad[i]);
				minLen = std::min(minLen, len);
				maxLen = std::max(maxLen, len);
			}
			if (minLen < 15.0) return false;
			if (maxLen / minLen > 8.0) return false;

			// 3) 面积占整图比例：排除过小碎片和几乎覆盖全图的假框
			const double area = static_cast<double>(cv::contourArea(quad));  // polygonArea 返回 float
			const double total = static_cast<double>(w) * static_cast<double>(h);
			if (area < 0.02 * total) return false;
			if (area > 0.95 * total) return false;

			// 4) 内角：每个角在 20° ~ 160° 之间，排除极端尖角
			for (int i = 0; i < 4; ++i) {
				const cv::Point& prev = quad[static_cast<size_t>((i + 3) % 4)];
				const cv::Point& cur = quad[static_cast<size_t>(i)];
				const cv::Point& next = quad[static_cast<size_t>((i + 1) % 4)];

				const cv::Point u = prev - cur;
				const cv::Point v = next - cur;
				const double denom = cv::norm(u) * cv::norm(v);
				if (denom == 0.0) return false;

				double cosA = u.ddot(v) / denom;   // ddot 返回 double，避免整数点积溢出
				cosA = std::clamp(cosA, -1.0, 1.0);
				const double deg = std::acos(cosA) * 180.0 / 3.14159265358979323846;
				if (deg < 20.0 || deg > 160.0) return false;
			}

			return true;
		}


		// 步骤 3：边缘图 → 最优四边形（小图坐标，最后乘回全分辨率）。
		// 大体流程与原 detectQuad 相同，只是换成 OpenCV：
		//   1) 连通域/轮廓：cv::findContours(edges, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE)
		//      或 cv::connectedComponentsWithStats(bin, labels, stats, centroids, 8, CV_32S)
		//   2) 面积过滤：cv::contourArea(contour)，剔除太小/太碎的轮廓
		//   3) 凸包：cv::convexHull(points, hull, true)
		//   4) 拟合四边形：cv::approxPolyDP(hull, approx, eps, true)（eps 可在 2.0 * 1.5 附近迭代重试）
		//      点数不足 4 时可用 cv::minAreaRect(hull) 的四个顶点兜底
		//   5) 校验/排序/评分：四角有效性、面积占比、居中程度、凸包/四边形面积比等，沿用原逻辑
		//   6) 坐标还原：乘以 frame 宽 / 小图宽，得到全分辨率坐标
		// 调试视图（可选）：
		//   连通块着色图可用 cv::applyColorMap 或直接逐像素填色转 ImageBuffer；
		//   凸包/四边形叠加用 cv::polylines / cv::fillPoly / cv::drawContours。
		struct QuadCvDebug {
			ImageBuffer components;   // 连通块着色图（RGB8）
			ImageBuffer hulls;        // 边缘底图 + 候选凸包（RGB8）
			std::vector<Quad> quads;  // 通过校验的候选四边形
		};

		// 调试图底图：边缘像素画成暗灰 (90)，其余黑，内部按 RGB 通道存放。
		cv::Mat makeHullsBase(const cv::Mat& edges) {
			cv::Mat base(edges.rows, edges.cols, CV_8UC3, cv::Scalar(0, 0, 0));
			for (int y = 0; y < edges.rows; ++y) {
				const uint8_t* src = edges.ptr<uint8_t>(y);
				uint8_t* dst = base.ptr<uint8_t>(y);
				for (int x = 0; x < edges.cols; ++x) {
					if (src[x]) {
						dst[x * 3 + 0] = 90;
						dst[x * 3 + 1] = 90;
						dst[x * 3 + 2] = 90;
					}
				}
			}
			return base;
		}

		Quad detectQuad(const cv::Mat& edges, int fullWidth, int fullHeight, QuadCvDebug* debug) {

			cv::Mat labels, stats, centroids;
			int n = cv::connectedComponentsWithStats(edges, labels, stats, centroids, 8, CV_32S);

			// 收集点
			std::vector<std::vector<cv::Point>> compPoints(n);
			for (int y = 0; y < labels.rows; ++y) {
				const int* row = labels.ptr<int>(y);
				for (int x = 0; x < labels.cols; ++x)
					if (row[x] > 0) compPoints[row[x]].emplace_back(x, y);
			}

			// 调试图 1：连通块着色（每个块一种色相，背景黑）。
			// 注意：Mat 按通道 0/1/2 存 R/G/B（copyToImageBuffer 当作 RGB8），
			//       所以这里 Vec3b 直接填 (r,g,b)，后面 polylines 的 Scalar 也要按 (r,g,b) 传。
			if (debug) {
				cv::Mat compView(edges.rows, edges.cols, CV_8UC3, cv::Scalar(0, 0, 0));
				for (int label = 1; label < n; ++label) {
					uint8_t r = 0, g = 0, b = 0;
					hsvToRgb(((label - 1) * 137) % 360, 220, 255, r, g, b);
					const cv::Vec3b color(r, g, b);
					for (const cv::Point& p : compPoints[static_cast<size_t>(label)]) {
						compView.at<cv::Vec3b>(p.y, p.x) = color;
					}
				}
				debug->components = copyToImageBuffer(compView);
			}

			struct Candidate {
				std::vector<cv::Point> hull;
				double hullArea;      // 凸包面积，用于排序（原实现按 polygonArea(hull) 排）
			};
			std::vector<Candidate> candidates;

			for (int label = 1; label < n; ++label) {
				int area = stats.at<int>(label, cv::CC_STAT_AREA);
				int width = stats.at<int>(label, cv::CC_STAT_WIDTH);
				int height = stats.at<int>(label, cv::CC_STAT_HEIGHT);
				// 原实现的 span = max - min，而 connectedComponents 的 width = max - min + 1，故减 1 对齐
				if (area < 80 || (width - 1) < 12 || (height - 1) < 12) continue;  // 粗过滤

				std::vector<cv::Point> hull;
				cv::convexHull(compPoints[static_cast<size_t>(label)], hull);
				if (hull.size() < 4) continue;
				const double hullArea = cv::contourArea(hull);
				if (hullArea < 1000.0) continue;

				candidates.push_back({ std::move(hull), hullArea });
			}

			// 按凸包面积从大到小，纸的边框通常排第一
			std::sort(candidates.begin(), candidates.end(),
				[](const Candidate& a, const Candidate& b) { return a.hullArea > b.hullArea; });

			// 调试图 2：把通过过滤的候选凸包按面积排序叠在暗边底图上（最大块固定绿色，其余按色相区分）。
			cv::Mat hullView;
			if (debug) {
				hullView = makeHullsBase(edges);
				for (size_t i = 0; i < candidates.size(); ++i) {
					uint8_t r = 0, g = 230, b = 0;
					if (i != 0) hsvToRgb(static_cast<int>((i * 67 + 20) % 360), 230, 255, r, g, b);
					const cv::Scalar color(r, g, b);   // Mat 是 RGB 顺序
					const auto& hull = candidates[i].hull;
					cv::polylines(hullView, std::vector<std::vector<cv::Point>>{ hull },
						/*isClosed=*/true, color, 1, cv::LINE_8);
					// 凸包顶点处点一个 3×3 小方块，方便看 DP 会拿到哪些顶点
					for (const cv::Point& v : hull) {
						cv::rectangle(hullView, cv::Point(v.x - 1, v.y - 1),
							cv::Point(v.x + 1, v.y + 1), color, cv::FILLED);
					}
				}
				debug->hulls = copyToImageBuffer(hullView);
			}

			// 依次尝试：DP 化简 → 校验 → 排序 → 缩放回全图坐标
			const float sx = static_cast<float>(fullWidth) / static_cast<float>(edges.cols);
			const float sy = static_cast<float>(fullHeight) / static_cast<float>(edges.rows);

			std::vector<Quad> candidateQuads;
			for (const Candidate& c : candidates) {
				int iter = 0;
				std::vector<cv::Point> quad_pts = approxQuad(c.hull, iter);
				if (!validateQuad(quad_pts, edges.cols, edges.rows))
					continue;

				const std::array<cv::Point, 4> ordered = orderCorners(quad_pts);

				Quad quad;
				quad.quadArea = static_cast<float>(cv::contourArea(quad_pts));
				quad.hullArea = static_cast<float>(c.hullArea);

				for (int i = 0; i < 4; ++i) {
					quad.x[static_cast<size_t>(i)] = static_cast<float>(ordered[static_cast<size_t>(i)].x) * sx;
					quad.y[static_cast<size_t>(i)] = static_cast<float>(ordered[static_cast<size_t>(i)].y) * sy;
				}
				quad.confidence = quad.hullArea > 0.f ? quad.quadArea / quad.hullArea : 0.f;
				quad.valid = true;
				candidateQuads.push_back(quad);
			}

			// 综合评分：置信度为主，面积和居中程度作为辅助权重。
			// 面积按本帧候选中的最大值归一化；中心权重让靠近画面中心的 quad 更优先。
			constexpr float kConfidenceWeight = 0.45f;
			constexpr float kQuadAreaWeight = 0.27f;
			constexpr float kHullAreaWeight = 0.18f;
			constexpr float kCenterWeight = 0.10f;
			constexpr float kMinConfidence = 0.7f;

			float maxQuadArea = 0.f;
			float maxHullArea = 0.f;
			for (const Quad& q : candidateQuads) {
				maxQuadArea = std::max(maxQuadArea, q.quadArea);
				maxHullArea = std::max(maxHullArea, q.hullArea);
			}

			const auto scoreOf = [&](const Quad& q) {
				const float quadNorm = maxQuadArea > 0.f ? q.quadArea / maxQuadArea : 0.f;
				const float hullNorm = maxHullArea > 0.f ? q.hullArea / maxHullArea : 0.f;

				// 四边形质心到画面中心的归一化距离：中心为 0，边缘中点为 1，角上约 1.414
				const float cx = (q.x[0] + q.x[1] + q.x[2] + q.x[3]) * 0.25f;
				const float cy = (q.y[0] + q.y[1] + q.y[2] + q.y[3]) * 0.25f;
				const float halfW = static_cast<float>(fullWidth) * 0.5f;
				const float halfH = static_cast<float>(fullHeight) * 0.5f;
				const float nx = halfW > 0.f ? (cx - halfW) / halfW : 0.f;
				const float ny = halfH > 0.f ? (cy - halfH) / halfH : 0.f;
				const float dist = std::sqrt(nx * nx + ny * ny);
				const float centerNorm = 1.f - std::clamp(dist, 0.f, 1.f);

				return kConfidenceWeight * q.confidence
					+ kQuadAreaWeight * quadNorm
					+ kHullAreaWeight * hullNorm
					+ kCenterWeight * centerNorm;
				};
			for (Quad& q : candidateQuads) {
				q.score = scoreOf(q);
			}

			// 先保证置信度达标（保持原有过滤门槛），达标者再按综合评分降序；0 号即最优。
			std::sort(candidateQuads.begin(), candidateQuads.end(),
				[](const Quad& a, const Quad& b) {
					const bool aEligible = a.confidence > kMinConfidence;
					const bool bEligible = b.confidence > kMinConfidence;
					if (aEligible != bEligible) return aEligible;

					if (a.score > b.score) return true;
					if (b.score > a.score) return false;

					return std::tie(a.confidence, a.quadArea, a.hullArea) >
						std::tie(b.confidence, b.quadArea, b.hullArea);
				});

			if (debug) debug->quads = candidateQuads;

			if (!candidateQuads.empty() && candidateQuads.front().confidence > kMinConfidence)
				return candidateQuads.front();

			return Quad{};
		}

		cv::Mat detectCanny(const cv::Mat& rgb, TimingReport& report) {
			cv::Mat gray, blur, edges;

			const auto tGray0 = Clock::now();
			cv::cvtColor(rgb, gray, cv::COLOR_RGB2GRAY);
			report.nodes.push_back({ "Gray", elapsedMs(tGray0) });

			const auto tBlur0 = Clock::now();
			cv::GaussianBlur(gray, blur, cv::Size(0, 0), 1.4, 1.4);
			report.nodes.push_back({ "GaussianBlur", elapsedMs(tBlur0) });

			const auto tCanny0 = Clock::now();
			cv::Canny(blur, edges, 50, 150);
			report.nodes.push_back({ "Canny", elapsedMs(tCanny0) });

			return edges;
		}

		// ---------------------------------------------------------------------
		// 后处理（与原 Scanner::postprocess 相同的算法与顺序，内部用 cv::Mat 实现）：
		//   阴影去除（可选）→ 灰度（Gray/Binarize）→ Otsu 二值化（Binarize）
		// ---------------------------------------------------------------------

		// 阴影去除：I = R * L，分块取亮度 85% 高分位估计光照 L，平滑+双线性插值后按比值拉平。
		ImageBuffer applyShadowRemoval(const ImageBuffer& src) {
			if (src.empty()) return {};

			const int w = src.width();
			const int h = src.height();
			const cv::Mat view = viewOf(src);
			const int ch = view.channels();
			if (w <= 0 || h <= 0 || ch <= 0) return src.clone();

			// 1) 亮度图：与原实现相同的浮点权重（RGB 顺序）
			cv::Mat lum(h, w, CV_8UC1);
			for (int y = 0; y < h; ++y) {
				const uint8_t* s = src.row(y);
				uint8_t* d = lum.ptr<uint8_t>(y);
				for (int x = 0; x < w; ++x) {
					const uint8_t* p = s + static_cast<size_t>(x) * static_cast<size_t>(ch);
					const float lumVal = ch >= 3
						? 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]
						: static_cast<float>(p[0]);
					d[x] = static_cast<uint8_t>(std::clamp(
						static_cast<int>(std::lround(lumVal)), 0, 255));
				}
			}

			// 2) 粗网格背景亮度：每块取 85% 高分位（忽略块内较暗的文字）
			const int cell = std::max(8, std::min(w, h) / 24);
			const int bw = (w + cell - 1) / cell;
			const int bh = (h + cell - 1) / cell;

			cv::Mat bg(bh, bw, CV_32F, cv::Scalar(255.f));
			for (int by = 0; by < bh; ++by) {
				for (int bx = 0; bx < bw; ++bx) {
					const int x0 = bx * cell;
					const int y0 = by * cell;
					const int x1 = std::min(x0 + cell, w);
					const int y1 = std::min(y0 + cell, h);

					cv::Mat block = lum(cv::Rect(x0, y0, x1 - x0, y1 - y0)).clone();
					cv::Mat flat = block.reshape(1, 1);   // 单行展平，便于排序
					cv::Mat sorted;
					cv::sort(flat, sorted, cv::SORT_ASCENDING);
					const size_t count = static_cast<size_t>(sorted.total());
					const size_t k = (count - 1) * 85 / 100;
					bg.at<float>(by, bx) = static_cast<float>(
						sorted.at<uint8_t>(0, static_cast<int>(k)));
				}
			}

			// 3) 3x3 平滑背景网格，避免块边界出现阶梯
			cv::Mat smooth(bh, bw, CV_32F, cv::Scalar(0.f));
			for (int by = 0; by < bh; ++by) {
				for (int bx = 0; bx < bw; ++bx) {
					float acc = 0.f;
					int n = 0;
					for (int dy = -1; dy <= 1; ++dy) {
						for (int dx = -1; dx <= 1; ++dx) {
							const int nx = bx + dx;
							const int ny = by + dy;
							if (nx < 0 || nx >= bw || ny < 0 || ny >= bh) continue;
							acc += bg.at<float>(ny, nx);
							++n;
						}
					}
					smooth.at<float>(by, bx) = acc / static_cast<float>(n);
				}
			}

			// 目标亮度取背景网格的平均值：整体亮度不变，只把不均匀拉平
			const float target = static_cast<float>(cv::sum(smooth)[0]) /
				static_cast<float>(bw * bh);
			if (target < 1.f) return src.clone();  // 全黑图，没有可校正的信息

			// 4) 逐像素双线性插值出局部背景亮度 L，计算 gain = target / L
			cv::Mat gain(h, w, CV_32F);
			for (int y = 0; y < h; ++y) {
				const float gy = std::clamp(
					(static_cast<float>(y) + 0.5f) / static_cast<float>(cell) - 0.5f,
					0.f, static_cast<float>(bh - 1));
				const int y0 = static_cast<int>(gy);
				const int y1 = std::min(y0 + 1, bh - 1);
				const float fy = gy - static_cast<float>(y0);

				for (int x = 0; x < w; ++x) {
					const float gx = std::clamp(
						(static_cast<float>(x) + 0.5f) / static_cast<float>(cell) - 0.5f,
						0.f, static_cast<float>(bw - 1));
					const int x0 = static_cast<int>(gx);
					const int x1 = std::min(x0 + 1, bw - 1);
					const float fx = gx - static_cast<float>(x0);

					const auto at = [&](int bx, int by) {
						return smooth.at<float>(by, bx);
						};
					const float top = at(x0, y0) * (1.f - fx) + at(x1, y0) * fx;
					const float bottom = at(x0, y1) * (1.f - fx) + at(x1, y1) * fx;
					const float background = std::max(top * (1.f - fy) + bottom * fy, 1.f);
					gain.at<float>(y, x) = std::min(target / background, 4.f);
				}
			}

			// 5) 每个颜色通道乘同一张 gain（保持色相），alpha 不变
			cv::Mat srcF;
			view.convertTo(srcF, CV_32F);
			std::vector<cv::Mat> chans;
			cv::split(srcF, chans);
			const int colorCh = std::min(ch, 3);
			for (int c = 0; c < colorCh; ++c) {
				chans[static_cast<size_t>(c)] = chans[static_cast<size_t>(c)].mul(gain);
			}

			cv::Mat outF;
			if (ch == 1) outF = chans[0];
			else cv::merge(chans, outF);

			cv::Mat out8;
			outF.convertTo(out8, CV_8UC(ch));
			return copyToImageBuffer(out8);
		}

		// 灰度：与原 ops::Gray 相同的定点权重（(77R + 150G + 29B) >> 8）。
		ImageBuffer toGrayCv(const ImageBuffer& src) {
			if (src.empty()) return {};
			if (src.format() == PixelFormat::Gray8) return src.clone();

			const cv::Mat view = viewOf(src);
			const int ch = view.channels();
			if (ch < 3) return src.clone();

			cv::Mat gray(view.rows, view.cols, CV_8UC1);
			for (int y = 0; y < view.rows; ++y) {
				const uint8_t* s = view.ptr<uint8_t>(y);
				uint8_t* d = gray.ptr<uint8_t>(y);
				for (int x = 0; x < view.cols; ++x) {
					const uint8_t* p = s + static_cast<size_t>(x) * static_cast<size_t>(ch);
					d[x] = static_cast<uint8_t>((77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8);
				}
			}
			return copyToImageBuffer(gray);
		}

		// 二值化：全局 Otsu，与原 applyBinarize 相同的直方图判据（严格大于阈值 → 255）。
		ImageBuffer binarizeOtsuCv(const ImageBuffer& src) {
			if (src.empty()) return {};
			if (src.format() != PixelFormat::Gray8) {
				return binarizeOtsuCv(toGrayCv(src));
			}

			const cv::Mat view = viewOf(src);
			const int w = view.cols;
			const int h = view.rows;
			const int total = w * h;
			if (total <= 0) return src.clone();

			int hist[256] = {};
			for (int y = 0; y < h; ++y) {
				const uint8_t* row = view.ptr<uint8_t>(y);
				for (int x = 0; x < w; ++x) ++hist[row[x]];
			}

			double sumTotal = 0.0;
			for (int i = 0; i < 256; ++i) {
				sumTotal += static_cast<double>(i) * hist[i];
			}

			double sumBg = 0.0;
			int countBg = 0;
			double bestVariance = -1.0;
			int bestT = 127;

			for (int t = 0; t < 256; ++t) {
				countBg += hist[t];
				sumBg += static_cast<double>(t) * hist[t];

				const int countFg = total - countBg;
				if (countBg == 0 || countFg == 0) continue;

				const double meanBg = sumBg / countBg;
				const double meanFg = (sumTotal - sumBg) / countFg;
				const double diff = meanBg - meanFg;
				const double variance = static_cast<double>(countBg) * countFg * diff * diff;
				if (variance > bestVariance) {
					bestVariance = variance;
					bestT = t;
				}
			}

			cv::Mat bin;
			cv::threshold(view, bin, bestT, 255, cv::THRESH_BINARY);
			return copyToImageBuffer(bin);
		}

	}  // namespace

	Scanner_CV::Scanner_CV() = default;
	Scanner_CV::~Scanner_CV() = default;

	bool Scanner_CV::init(float downsampleRatio, const std::string& modelPath) {
		downsampleRatio_ = downsampleRatio;
		last_ = TimingReport{};
		lastEdgesBuf_.clear();
		debugComponents_.clear();
		debugHulls_.clear();
		debugQuads_.clear();

		onnxModel_ = std::make_unique<OnnxModel>();
		onnxAvailable_ = onnxModel_->load(modelPath);
		return true;
	}

	const ImageBuffer* Scanner_CV::lastEdges() const {
		return lastEdgesBuf_.empty() ? nullptr : &lastEdgesBuf_;
	}

	const ImageBuffer* Scanner_CV::lastComponentsView() const {
		return debugComponents_.empty() ? nullptr : &debugComponents_;
	}

	const ImageBuffer* Scanner_CV::lastHullsView() const {
		return debugHulls_.empty() ? nullptr : &debugHulls_;
	}

	Quad Scanner_CV::detect(const ImageBuffer& frame) {
		lastEdgesBuf_ = ImageBuffer{};
		if (frame.empty()) return {};

		TimingReport report;
		cv::Mat edges;

		// 步骤 0：降采样（默认缩到一半）
		const cv::Mat frameMat = viewOf(frame);
		cv::Mat smallMat;
		const auto tDown0 = Clock::now();
		cv::resize(frameMat, smallMat, cv::Size(frameMat.cols / 2, frameMat.rows / 2), 0, 0, cv::INTER_AREA);
		report.nodes.push_back({ "Downsample", elapsedMs(tDown0) });

		// 步骤 1：ONNX 分割（复用 OnnxModel::GetMask）
		//   输入要求 RGB8 的 ImageBuffer；可先用 copyToImageBuffer(smallMat) 得到小图，
		//   再调 onnxModel_->GetMask(small, mask, &err)。
		//   小图 copy 会多一次内存拷贝，后续可考虑给 OnnxModel 增加 cv::Mat 入口。
		if (onnxAvailable_ && onnxModel_) {
			ImageBuffer mask;
			std::string err;

			const auto t0 = std::chrono::steady_clock::now();
			const ImageBuffer smallBuffer = copyToImageBuffer(smallMat);
			const bool ok = onnxModel_->GetMask(smallBuffer, mask, &err);
			const auto t1 = std::chrono::steady_clock::now();
			report.nodes.push_back({ "ONNX", std::chrono::duration<double, std::milli>(t1 - t0).count() });

			if (ok) {
				// mask → 边界图
				const auto tMask0 = Clock::now();
				edges = makeMaskBoundary(viewOf(mask));
				const auto tMask1 = Clock::now();
				report.nodes.push_back({ "MaskEdge", std::chrono::duration<double, std::milli>(tMask1 - tMask0).count() });
			}
		}

		// ONNX 不可用时走兜底 Canny
		if (edges.empty()) {
			edges = detectCanny(smallMat, report);
		}

		if (edges.empty()) return {};

		// 小图边界图保存给 Edge View
		lastEdgesBuf_ = copyToImageBuffer(edges);

		// 四边形拟合
		QuadCvDebug debug;
		const auto t0 = Clock::now();
		Quad q = detectQuad(edges, frame.width(), frame.height(), debugEnabled_ ? &debug : nullptr);
		report.nodes.push_back({ "QuadFit", elapsedMs(t0) });

		if (debugEnabled_) {
			debugComponents_ = std::move(debug.components);
			debugHulls_ = std::move(debug.hulls);
			debugQuads_ = std::move(debug.quads);
		}
		else {
			debugComponents_ = ImageBuffer{};
			debugHulls_ = ImageBuffer{};
			debugQuads_.clear();
		}

		report.totalMs = 0.0;
		for (const auto& n : report.nodes) report.totalMs += n.ms;
		last_ = std::move(report);
		return q;
	}

	ImageBuffer Scanner_CV::correct(const ImageBuffer& frame, const Quad& quad, const Options& /*option*/) {
		if (frame.empty() || !quad.valid) return {};

		// 检测到的四个角（照片坐标），顺序：TL, TR, BR, BL
		const Eigen::Vector2d tl(quad.x[0], quad.y[0]);
		const Eigen::Vector2d tr(quad.x[1], quad.y[1]);
		const Eigen::Vector2d br(quad.x[2], quad.y[2]);
		const Eigen::Vector2d bl(quad.x[3], quad.y[3]);

		const double topLen = (tr - tl).norm();
		const double bottomLen = (bl - br).norm();
		const double leftLen = (bl - tl).norm();
		const double rightLen = (tr - br).norm();

		const int outW = std::clamp(static_cast<int>(std::lround((topLen + bottomLen) * 0.5)), 32, 4096);
		const int outH = std::clamp(static_cast<int>(std::lround((leftLen + rightLen) * 0.5)), 32, 4096);

		cv::Point2f from[4] = { cv::Point2f(tl.x(),tl.y()), cv::Point2f(tr.x(),tr.y()), cv::Point2f(br.x(),br.y()), cv::Point2f(bl.x(),bl.y()) };
		cv::Point2f to[4] = { cv::Point2f(0,0), cv::Point2f(outW,0), cv::Point2f(outW,outH), cv::Point2f(0,outH) };

		cv::Mat H = cv::getPerspectiveTransform(from, to, cv::DECOMP_LU);

		cv::Mat warped;
		cv::warpPerspective(viewOf(frame), warped, H, cv::Size(outW, outH), cv::INTER_CUBIC, cv::BORDER_REPLICATE);

		return copyToImageBuffer(warped);
	}

	ImageBuffer Scanner_CV::postprocess(const ImageBuffer& corrected, const Options& option) {
		if (corrected.empty()) return {};

		// 与原 Scanner::postprocess 顺序一致，每次都从原始矫正图重新处理：
		// 阴影去除（可选）→ 灰度（Gray/Binarize）→ 二值化（Binarize）
		ImageBuffer cur = corrected;

		if (option.shadowRemoval) {
			cur = applyShadowRemoval(cur);
			if (cur.empty()) return {};
		}

		const bool needGray = option.mode == OutputMode::Gray || option.mode == OutputMode::Binarize;
		if (needGray && cur.format() != PixelFormat::Gray8) {
			cur = toGrayCv(cur);
			if (cur.empty()) return {};
		}

		if (option.mode == OutputMode::Binarize) {
			cur = binarizeOtsuCv(cur);
			if (cur.empty()) return {};
		}

		return cur;
	}

}  // namespace imgcore
