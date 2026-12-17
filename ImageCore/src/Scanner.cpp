#include "imgcore/Scanner.h"

#include <cstring>

#include "imgcore/Ops.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <tuple>
#include <Eigen/Core>
#include <Eigen/LU>

namespace imgcore {

	using Point = Eigen::Vector2i;

	namespace {
		// 两个 2D 向量的叉积（返回标量）
		long long cross(const Point& a, const Point& b) {
			return static_cast<long long>(a.x()) * b.y()
				- static_cast<long long>(a.y()) * b.x();
		}

		// 更常用的三点形式：向量 OA 和 OB 的叉积
		long long cross(const Point& o, const Point& a, const Point& b) {
			const long long ax = static_cast<long long>(a.x()) - o.x();
			const long long ay = static_cast<long long>(a.y()) - o.y();
			const long long bx = static_cast<long long>(b.x()) - o.x();
			const long long by = static_cast<long long>(b.y()) - o.y();
			return ax * by - ay * bx;
		}

		double pointLineDist(const Point& a, const Point& b, const Point& p) {
			const double dx = static_cast<double>(b.x() - a.x());
			const double dy = static_cast<double>(b.y() - a.y());
			const double len = std::hypot(dx, dy);   // |ab|
			if (len == 0.0) {                        // a、b 重合的退化情况
				return std::hypot(static_cast<double>(p.x() - a.x()), static_cast<double>(p.y() - a.y()));
			}
			const double cr = static_cast<double>(cross(a, b, p));
			return std::abs(cr) / len;
		}

		double sqDist(const Point& a, const Point& b) {
			return (a.cast<double>() - b.cast<double>()).squaredNorm();
		}

		// ---- 调试视图绘制（只用于 Debug View，不参与检测逻辑） ----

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

		void putPixel(ImageBuffer& img, int x, int y, uint8_t r, uint8_t g, uint8_t b) {
			if (x < 0 || y < 0 || x >= img.width() || y >= img.height()) return;
			uint8_t* p = img.row(y) + static_cast<size_t>(x) * 3;
			p[0] = r;
			p[1] = g;
			p[2] = b;
		}

		void drawLine(ImageBuffer& img, const Point& a, const Point& b,
			uint8_t r, uint8_t g, uint8_t bl) {
			int x0 = a.x();
			int y0 = a.y();
			const int x1 = b.x();
			const int y1 = b.y();
			const int dx = std::abs(x1 - x0);
			const int dy = -std::abs(y1 - y0);
			const int sx = x0 < x1 ? 1 : -1;
			const int sy = y0 < y1 ? 1 : -1;
			int err = dx + dy;
			for (;;) {
				putPixel(img, x0, y0, r, g, bl);
				if (x0 == x1 && y0 == y1) break;
				const int e2 = 2 * err;
				if (e2 >= dy) { err += dy; x0 += sx; }
				if (e2 <= dx) { err += dx; y0 += sy; }
			}
		}

		// 把 edges 复制成暗灰底的 RGB8 图，方便在上面叠彩色线
		ImageBuffer makeDimEdgeBase(const ImageBuffer& edges) {
			ImageBuffer out(edges.width(), edges.height(), PixelFormat::RGB8);
			if (out.empty()) return out;
			for (int y = 0; y < edges.height(); ++y) {
				const uint8_t* src = edges.row(y);
				uint8_t* dst = out.row(y);
				for (int x = 0; x < edges.width(); ++x) {
					const uint8_t v = src[x] ? 90 : 0;
					dst[x * 3 + 0] = v;
					dst[x * 3 + 1] = v;
					dst[x * 3 + 2] = v;
				}
			}
			return out;
		}

		ImageBuffer makeMaskBoundary(const ImageBuffer& mask) {
			const int w = mask.width(), h = mask.height();
			ImageBuffer out(w, h, PixelFormat::Gray8);
			for (int y = 0; y < h; ++y) {
				const uint8_t* src = mask.row(y);
				uint8_t* dst = out.row(y);
				for (int x = 0; x < w; ++x) {
					if (src[x] <= 127) { dst[x] = 0; continue; }
					const bool edge =
						x == 0 || src[x - 1] <= 127 ||
						x == w - 1 || src[x + 1] <= 127 ||
						y == 0 || mask.row(y - 1)[x] <= 127 ||
						y == h - 1 || mask.row(y + 1)[x] <= 127;
					dst[x] = edge ? 255 : 0;
				}
			}
			return out;
		}

		double sum(const std::vector<NodeTiming>& nodes) {
			double total = 0.0;
			for (const NodeTiming& node : nodes) total += node.ms;
			return total;
		}

	}

	// detectQuad 的调试输出（仅当调用方传指针时生成）
	struct QuadDetectDebug {
		ImageBuffer components;   // 连通块着色图
		ImageBuffer hulls;        // 边缘底图 + 候选凸包
		std::vector<Quad> quads;  // 通过校验的候选四边形（评分降序）
	};

	struct Component {
		std::vector<Point> points;
		Point min;
		Point max;
	};

	Scanner::Scanner() = default;

	bool Scanner::init(float downsampleRatio, const std::string& modelPath) {
		downsampleRatio_ = downsampleRatio;

		detectGraph_ = ImageGraph{};
		const Handle gray = detectGraph_.addNode("Gray", { kGraphInput }, ops::Gray);
		const Handle small = detectGraph_.addNode("Downsample2x", { gray }, ops::Downsample2x);

		// 降采样后在小图上做高斯：既给 Canny 去噪，又比全分辨率便宜 4 倍
		const float sigma = 1.4f;
		const Handle blurred = detectGraph_.addNode("GaussianBlur", { small }, [sigma](const ops::OpInputs& in) { return ops::GaussianBlur(in, sigma); });

		const float low = 50.f;
		const float high = 150.f;
		cannyHandle_ = detectGraph_.addNode("Canny", { blurred }, [low, high](const ops::OpInputs& in) { return ops::Canny(in, low, high); });

		detectGraph_.compile();
		last_ = TimingReport{};

		onnxModel_ = std::make_unique<OnnxModel>();
		onnxAvailable_ = onnxModel_->load(modelPath);

		return true;
	}

	const ImageBuffer* Scanner::lastEdges() const {
		return lastEdgesBuf_.empty() ? nullptr : &lastEdgesBuf_;
	}

	std::vector<Component> findComponents(const ImageBuffer& edges) {
		std::vector<Component> comps;
		if (edges.empty() || edges.format() != PixelFormat::Gray8) return comps;

		const int w = edges.width();
		const int h = edges.height();
		std::vector<int> label(static_cast<size_t>(w) * h, -1);

		std::vector<int> queue;
		queue.reserve(4096);

		static constexpr int kDx[8] = { -1, 0, 1, -1, 1, -1, 0, 1 };
		static constexpr int kDy[8] = { -1,-1,-1,  0, 0,  1, 1, 1 };

		for (int y = 0; y < h; ++y) {
			const uint8_t* row = edges.row(y);
			for (int x = 0; x < w; ++x) {
				if (row[x] == 0) continue;
				const int start_idx = y * w + x;
				if (label[start_idx] != -1) continue;

				const int id = static_cast<int>(comps.size());
				Component comp;
				comp.min = comp.max = Point(x, y);

				queue.clear();
				label[start_idx] = id;
				queue.push_back(start_idx);

				for (size_t head = 0; head < queue.size(); ++head) {
					const int p = queue[head];
					const int px = p % w;
					const int py = p / w;

					const Point pt(px, py);
					comp.points.push_back(pt);
					comp.min = comp.min.cwiseMin(pt);
					comp.max = comp.max.cwiseMax(pt);

					for (int k = 0; k < 8; k++)
					{
						const int nx = px + kDx[k];
						const int ny = py + kDy[k];
						if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;

						const int q = ny * w + nx;
						if (label[q] != -1) continue;
						if (edges.row(ny)[nx] == 0) continue;

						queue.push_back(q);
						label[q] = id;
					}
				}

				comps.push_back(std::move(comp));
			}
		}

		return comps;
	}

	std::vector<Point> convexHull(std::vector<Point> pts)
	{
		if (pts.size() <= 1) return pts;

		std::sort(pts.begin(), pts.end(), [](const Point& a, const Point& b) {
			return a.x() != b.x() ? a.x() < b.x() : a.y() < b.y();
			});

		pts.erase(
			std::unique(pts.begin(), pts.end(), [](const Point& a, const Point& b) {
				return a.x() == b.x() && a.y() == b.y();
				})
			,
			pts.end()
		);

		if (pts.size() <= 2) return pts;

		std::vector<Point> lower, upper;
		lower.reserve(pts.size());
		upper.reserve(pts.size());

		for (auto& p : pts)
		{
			while (lower.size() >= 2 && cross(lower[lower.size() - 2], lower.back(), p) <= 0)
			{
				lower.pop_back();
			}
			lower.push_back(p);
		}

		for (auto it = pts.rbegin(); it != pts.rend(); it++)
		{
			const auto& p = *it;
			while (upper.size() >= 2 && cross(upper[upper.size() - 2], upper.back(), p) <= 0)
			{
				upper.pop_back();
			}
			upper.push_back(p);
		}

		lower.pop_back();	//去除重复点
		upper.pop_back();	//去除重复点

		lower.insert(lower.end(), upper.begin(), upper.end());
		return lower;
	}

	float polygonArea(const std::vector<Point>& poly) {
		const size_t n = poly.size();
		if (n < 3)
			return 0;

		float sum = 0;
		for (size_t i = 1; i < n - 1; i++) {
			sum += cross(poly[0], poly[i], poly[i + 1]);
		}

		return (sum < 0 ? -sum : sum) / 2.f;
	}

	void dpChain(const std::vector<Point>& chain, double eps, size_t i, size_t j, std::vector<uint8_t>& keep)
	{
		if (j <= i + 1) return;

		double maxD = -1.0;

		size_t best = i;

		for (size_t k = i + 1; k < j; k++)
		{
			auto dis = pointLineDist(chain[i], chain[j], chain[k]);
			if (dis > maxD)
			{
				maxD = dis;
				best = k;
			}

		}

		if (maxD > eps)
		{
			keep[best] = 1;
			dpChain(chain, eps, i, best, keep);
			dpChain(chain, eps, best, j, keep);
		}
	}

	std::vector<Point> simplifyChain(const std::vector<Point>& chain, double eps)
	{
		if (chain.size() <= 2) return chain;

		std::vector<uint8_t> keep(chain.size(), 0);
		keep.front() = 1;   // 首尾端点固定保留
		keep.back() = 1;
		dpChain(chain, eps, 0, chain.size() - 1, keep);

		std::vector<Point> result;
		result.reserve(chain.size());
		for (size_t i = 0; i < keep.size(); i++) {
			if (keep[i] != 0)
				result.push_back(chain[i]);
		}

		return result;
	}

	std::vector<Point> approxWithEps(const std::vector<Point>& hull, double eps)
	{
		if (hull.size() <= 4) return hull;

		size_t farIndex = hull.size() - 1;
		double maxD = -1.0;
		for (size_t i = 1; i < hull.size(); i++)
		{
			const auto& pts = hull[i];
			double dis = sqDist(pts, hull[0]);
			if (dis > maxD)
			{
				farIndex = i;
				maxD = dis;
			}
		}

		// 链 1：顺着数组从 0 走到 k（包含两端）
		std::vector<Point> chain1(hull.begin(), hull.begin() + static_cast<std::ptrdiff_t>(farIndex) + 1);

		// 链 2：从 k 走到末尾 n-1，再绕回 0
		std::vector<Point> chain2;
		chain2.reserve(hull.size() - farIndex + 1);
		chain2.insert(chain2.end(), hull.begin() + static_cast<std::ptrdiff_t>(farIndex), hull.end());
		chain2.push_back(hull[0]);   // 闭合：回到起点

		std::vector<Point> a = simplifyChain(chain1, eps);
		std::vector<Point> b = simplifyChain(chain2, eps);

		std::vector<Point> quad;
		quad.insert(quad.end(), a.begin(), a.end());
		for (size_t i = 1; i + 1 < b.size(); ++i) {
			quad.push_back(b[i]);
		}
		return quad;
	}

	// 按质心极角顺时针排序，并循环移位到 x+y 最小的点（TL），输出 TL, TR, BR, BL
	std::array<Point, 4> orderCorners(const std::vector<Point>& quad) {
		std::array<Point, 4> pts{};
		for (int i = 0; i < 4; ++i) pts[static_cast<size_t>(i)] = quad[static_cast<size_t>(i)];

		double cx = 0.0, cy = 0.0;
		for (const Point& p : pts) {
			cx += p.x();
			cy += p.y();
		}
		cx /= 4.0;
		cy /= 4.0;

		std::sort(pts.begin(), pts.end(), [cx, cy](const Point& a, const Point& b) {
			const double aa = std::atan2(static_cast<double>(a.y()) - cy, static_cast<double>(a.x()) - cx);
			const double ab = std::atan2(static_cast<double>(b.y()) - cy, static_cast<double>(b.x()) - cx);
			return aa < ab;
			});

		int tl = 0;
		for (int i = 1; i < 4; ++i) {
			const int sa = pts[static_cast<size_t>(i)].x() + pts[static_cast<size_t>(i)].y();
			const int sb = pts[static_cast<size_t>(tl)].x() + pts[static_cast<size_t>(tl)].y();
			if (sa < sb) tl = i;
		}

		std::array<Point, 4> out{};
		for (int i = 0; i < 4; ++i) {
			out[static_cast<size_t>(i)] = pts[static_cast<size_t>((tl + i) % 4)];
		}
		return out;
	}

	std::vector<Point> approxQuad(const std::vector<Point>& hull, int& iteration) {
		double eps = 2.0;
		std::vector<Point> quad;

		for (iteration = 0; iteration < 8; ++iteration) {
			quad = approxWithEps(hull, eps);

			if (quad.size() == 4) return quad;   // 成功
			if (quad.size() < 4) break;          // eps 太大，角都削没了，没救
			eps *= 1.5;                          // 点还太多，放宽重试
		}
		return quad;   // 不是 4 个点，调用方校验会淘汰
	}

	bool validateQuad(const std::vector<Point>& quad, int w, int h) {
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
			const Eigen::Vector2d d =
				(quad[static_cast<size_t>((i + 1) % 4)] - quad[static_cast<size_t>(i)]).cast<double>();
			const double len = d.norm();
			minLen = std::min(minLen, len);
			maxLen = std::max(maxLen, len);
		}
		if (minLen < 15.0) return false;
		if (maxLen / minLen > 8.0) return false;

		// 3) 面积占整图比例：排除过小碎片和几乎覆盖全图的假框
		const double area = static_cast<double>(polygonArea(quad));  // polygonArea 返回 float
		const double total = static_cast<double>(w) * static_cast<double>(h);
		if (area < 0.02 * total) return false;
		if (area > 0.95 * total) return false;

		// 4) 内角：每个角在 20° ~ 160° 之间，排除极端尖角
		for (int i = 0; i < 4; ++i) {
			const Point& prev = quad[static_cast<size_t>((i + 3) % 4)];
			const Point& cur = quad[static_cast<size_t>(i)];
			const Point& next = quad[static_cast<size_t>((i + 1) % 4)];

			const Eigen::Vector2d u = (prev - cur).cast<double>();
			const Eigen::Vector2d v = (next - cur).cast<double>();
			const double denom = u.norm() * v.norm();
			if (denom == 0.0) return false;

			double cosA = u.dot(v) / denom;
			cosA = std::clamp(cosA, -1.0, 1.0);
			const double deg = std::acos(cosA) * 180.0 / 3.14159265358979323846;
			if (deg < 20.0 || deg > 160.0) return false;
		}

		return true;
	}

	const ImageBuffer* Scanner::lastComponentsView() const {
		return debugComponents_.empty() ? nullptr : &debugComponents_;
	}

	const ImageBuffer* Scanner::lastHullsView() const {
		return debugHulls_.empty() ? nullptr : &debugHulls_;
	}

	Quad detectQuad(const ImageBuffer& edges, int fullWidth, int fullHeight, QuadDetectDebug* debug = nullptr) {
		if (edges.empty())
			return Quad();

		std::vector<Component> components = findComponents(edges);		// 8 邻域 BFS

		// 调试图 1：连通块着色（每个块一种色相，背景黑）
		if (debug) {
			debug->components.allocate(edges.width(), edges.height(), PixelFormat::RGB8);
			if (!debug->components.empty()) {
				std::memset(debug->components.data(), 0, debug->components.byteSize());
				for (size_t i = 0; i < components.size(); ++i) {
					uint8_t r = 0, g = 0, b = 0;
					hsvToRgb(static_cast<int>((i * 137) % 360), 220, 255, r, g, b);
					for (const Point& p : components[i].points) {
						putPixel(debug->components, p.x(), p.y(), r, g, b);
					}
				}
			}
			debug->hulls = makeDimEdgeBase(edges);
		}

		struct Candidate {
			std::vector<Point> hull;
			long long area;       // 凸包面积，用于排序
		};
		std::vector<Candidate> candidates;

		for (Component& comp : components) {
			// 1. 粗过滤：碎点、短线直接扔掉
			if (comp.points.size() < 80) continue;
			const Point span = comp.max - comp.min;      // 包围盒尺寸
			if (span.x() < 12 || span.y() < 12) continue;

			// 2. 剩下的才求凸包
			std::vector<Point> hull = convexHull(comp.points);
			if (hull.size() < 4) continue;               // 共线/退化点集

			// 3. 面积太小的也不像纸框
			const long long area = static_cast<long long>(polygonArea(hull));   // 凸包面积
			if (area < 1000.f) continue;             // 阈值按 640×360 调

			candidates.push_back({ std::move(hull), area });
		}

		// 4. 按凸包面积从大到小，纸的边框通常排第一
		std::sort(candidates.begin(), candidates.end(),
			[](const Candidate& a, const Candidate& b) { return a.area > b.area; });

		// 调试图 2：把通过过滤的候选凸包按面积排序叠在暗边底图上（最大块固定绿色，其余按色相区分）
		if (debug && !debug->hulls.empty()) {
			for (size_t i = 0; i < candidates.size(); ++i) {
				uint8_t r = 0, g = 230, b = 0;
				if (i != 0) hsvToRgb(static_cast<int>((i * 67 + 20) % 360), 230, 255, r, g, b);
				const std::vector<Point>& hull = candidates[i].hull;
				for (size_t k = 0; k < hull.size(); ++k) {
					drawLine(debug->hulls, hull[k], hull[(k + 1) % hull.size()], r, g, b);
				}
				// 凸包顶点处点一个小方块，方便看 DP 会拿到哪些顶点
				for (const Point& v : hull) {
					for (int dy = -1; dy <= 1; ++dy) {
						for (int dx = -1; dx <= 1; ++dx) {
							putPixel(debug->hulls, v.x() + dx, v.y() + dy, r, g, b);
						}
					}
				}
			}
		}

		// 5. 依次尝试：DP 化简 → 校验 → 排序 → 缩放回全图坐标
		const float sx = static_cast<float>(fullWidth) / static_cast<float>(edges.width());
		const float sy = static_cast<float>(fullHeight) / static_cast<float>(edges.height());

		std::vector<Quad> candidateQuads;
		for (const Candidate& c : candidates) {
			int iter = 0;
			std::vector<Point> quad_pts = approxQuad(c.hull, iter);
			if (!validateQuad(quad_pts, edges.width(), edges.height()))
				continue;

			const std::array<Point, 4> ordered = orderCorners(quad_pts);

			Quad quad;
			quad.quadArea = polygonArea(quad_pts);
			quad.hullArea = polygonArea(c.hull);

			for (int i = 0; i < 4; ++i) {
				quad.x[static_cast<size_t>(i)] = static_cast<float>(ordered[static_cast<size_t>(i)].x()) * sx;
				quad.y[static_cast<size_t>(i)] = static_cast<float>(ordered[static_cast<size_t>(i)].y()) * sy;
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

	Quad Scanner::detect(const ImageBuffer& frame) {
		lastEdgesBuf_ = ImageBuffer{};
		if (frame.empty()) return {};

		ImageBuffer edgesBuf;
		const ImageBuffer* edges = nullptr;
		TimingReport report;

		if (onnxAvailable_ && onnxModel_) {
			ImageBuffer mask;
			std::string err;

			const auto t0 = std::chrono::steady_clock::now();
			const ImageBuffer smallBuffer = ops::Downsample2x({ &frame });
			const bool ok = onnxModel_->GetMask(smallBuffer, mask, &err);
			const auto t1 = std::chrono::steady_clock::now();
			report.nodes.push_back({ "ONNX", std::chrono::duration<double, std::milli>(t1 - t0).count() });

			if (ok) {
				// mask → 边界图
				const auto t0 = std::chrono::steady_clock::now();
				edgesBuf = makeMaskBoundary(mask);
				edges = &edgesBuf;
				const auto t1 = std::chrono::steady_clock::now();
				report.nodes.push_back({ "MaskEdge", std::chrono::duration<double, std::milli>(t1 - t0).count() });
			}
		}

		if (!edges) {
			// 兜底：模型未加载 / 推理失败时走原来的 Canny 图
			detectGraph_.execute(frame);
			edges = detectGraph_.result(cannyHandle_);
			if (!edges) return {};
			const auto& fallbackTimings = detectGraph_.timings();
			report.nodes.insert(report.nodes.end(), fallbackTimings.begin(), fallbackTimings.end());
		}

		// 保存本次实际使用的边缘图供 Edge View 读取（浅拷贝，与 edges 共享同一份像素）
		lastEdgesBuf_ = *edges;

		QuadDetectDebug debug;
		const auto t0 = std::chrono::steady_clock::now();
		Quad q = detectQuad(*edges, frame.width(), frame.height(), debugEnabled_ ? &debug : nullptr);
		const auto t1 = std::chrono::steady_clock::now();
		report.nodes.push_back({ "QuadFit", std::chrono::duration<double, std::milli>(t1 - t0).count() });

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

		report.totalMs = sum(report.nodes);

		last_ = std::move(report);
		return q;
	}

	ImageBuffer Scanner::correct(const ImageBuffer& frame, const Quad& quad, const Options& /*option*/) {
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

		const std::array<Eigen::Vector2d, 4> from = {
			Eigen::Vector2d(0.0, 0.0),
			Eigen::Vector2d(static_cast<double>(outW), 0.0),
			Eigen::Vector2d(static_cast<double>(outW), static_cast<double>(outH)),
			Eigen::Vector2d(0.0, static_cast<double>(outH)),
		};
		const std::array<Eigen::Vector2d, 4> to = { tl, tr, br, bl };

		Eigen::Matrix<double, 8, 8> A = Eigen::Matrix<double, 8, 8>::Zero();
		Eigen::Matrix<double, 8, 1> rhs = Eigen::Matrix<double, 8, 1>::Zero();

		for (int i = 0; i < 4; ++i) {
			const double x = from[i].x();
			const double y = from[i].y();
			const double u = to[i].x();
			const double v = to[i].y();

			const int r1 = i * 2;
			const int r2 = r1 + 1;

			A(r1, 0) = x; A(r1, 1) = y; A(r1, 2) = 1.0;
			A(r1, 3) = 0.0; A(r1, 4) = 0.0; A(r1, 5) = 0.0;
			A(r1, 6) = -u * x; A(r1, 7) = -u * y;

			A(r2, 0) = 0.0; A(r2, 1) = 0.0; A(r2, 2) = 0.0;
			A(r2, 3) = x; A(r2, 4) = y; A(r2, 5) = 1.0;
			A(r2, 6) = -v * x; A(r2, 7) = -v * y;

			rhs(r1) = u;
			rhs(r2) = v;
		}

		Eigen::FullPivLU<Eigen::Matrix<double, 8, 8>> lu(A);
		if (lu.rank() < 8) return {};                 // 四点退化，无唯一解
		const Eigen::Matrix<double, 8, 1> h = lu.solve(rhs);
		if (!h.allFinite()) return {};

		// 检查误差
		const double residual = (A * h - rhs).norm();
		if (residual > 1e-6 * std::max(1.0, rhs.norm())) return {};

		const Eigen::Matrix3d H =
			(Eigen::Matrix3d() <<
				h(0), h(1), h(2),
				h(3), h(4), h(5),
				h(6), h(7), 1.0
				).finished();

		ImageBuffer out(outW, outH, frame.format());
		if (out.empty()) return {};

		const int channels = out.channels();
		const int srcW = frame.width();
		const int srcH = frame.height();

		for (int y = 0; y < outH; ++y) {
			uint8_t* dstRow = out.row(y);
			for (int x = 0; x < outW; ++x) {
				uint8_t* dst = dstRow + static_cast<size_t>(x) * channels;

				const double px = static_cast<double>(x) + 0.5;
				const double py = static_cast<double>(y) + 0.5;

				Eigen::Vector3d p = Eigen::Vector3d(px, py, 1.0);
				Eigen::Vector3d q = H * p;

				if (std::abs(q.z()) < 1e-12)
				{
					for (int c = 0; c < channels; ++c)
						dst[c] = 0;
					continue;
				}

				const double sx = q.x() / q.z();
				const double sy = q.y() / q.z();

				if (!(
					sx >= 0.0 && sy >= 0.0 &&
					sx <= static_cast<double>(srcW - 1) &&
					sy <= static_cast<double>(srcH - 1)
					)
					)
				{
					for (int c = 0; c < channels; ++c)
						dst[c] = 0;
					continue;
				}


				// 双线性插值
				const int x0 = static_cast<int>(sx);
				const int y0 = static_cast<int>(sy);
				const int x1 = std::min(x0 + 1, srcW - 1);
				const int y1 = std::min(y0 + 1, srcH - 1);
				const double fx = sx - x0;
				const double fy = sy - y0;

				const uint8_t* p00 = frame.row(y0) + static_cast<size_t>(x0) * channels;
				const uint8_t* p01 = frame.row(y0) + static_cast<size_t>(x1) * channels;
				const uint8_t* p10 = frame.row(y1) + static_cast<size_t>(x0) * channels;
				const uint8_t* p11 = frame.row(y1) + static_cast<size_t>(x1) * channels;

				for (int k = 0; k < channels; k++)
				{
					const double top = p00[k] * (1.0 - fx) + p01[k] * fx;
					const double bottom = p10[k] * (1.0 - fx) + p11[k] * fx;
					const double val = top * (1.0 - fy) + bottom * fy;
					dst[k] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(val)), 0, 255));
				}

			}
		}

		return out;
	}

	namespace {

		uint8_t clampByte(float v) {
			return static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v)), 0, 255));
		}

		// 阴影去除：估计背景光照后按比值校正。
		// 模型：观测图 I(x,y) = R(x,y) * L(x,y)，其中 R 是纸面/文字本身的反射率，
		// L 是缓慢变化的光照（阴影）。把 L 除回去即可得到近似均匀光照下的 R。
		// 做法：把图分成约 24x24 个块，每块取亮度的 85% 高分位作为该处 L 的估计。
		// 不用均值是因为块里的文字/图案会把均值拉低；高分位相当于忽略最暗的
		// 那部分内容，更接近纸面本身的亮度。之后再平滑+双线性插值到每个像素。
		ImageBuffer applyShadowRemoval(const ImageBuffer& src) {
			const int w = src.width();
			const int h = src.height();
			const int ch = src.channels();
			if (w <= 0 || h <= 0 || ch <= 0) return src.clone();

			// 1) 粗网格背景亮度：收集每块内所有像素的亮度，取 85% 高分位
			const int cell = std::max(8, std::min(w, h) / 24);
			const int bw = (w + cell - 1) / cell;
			const int bh = (h + cell - 1) / cell;
			const size_t blockCount = static_cast<size_t>(bw) * static_cast<size_t>(bh);
			std::vector<std::vector<uint8_t>> samples(blockCount);

			for (int y = 0; y < h; ++y) {
				const uint8_t* row = src.row(y);
				const size_t blockRow = static_cast<size_t>(y / cell) * static_cast<size_t>(bw);
				for (int x = 0; x < w; ++x) {
					const uint8_t* p = row + static_cast<size_t>(x) * static_cast<size_t>(ch);
					const float lum = ch >= 3
						? 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]
						: static_cast<float>(p[0]);
					const size_t bi = blockRow + static_cast<size_t>(x / cell);
					samples[bi].push_back(static_cast<uint8_t>(
						std::clamp(static_cast<int>(std::lround(lum)), 0, 255)));
				}
			}

			std::vector<float> bg(blockCount, 255.f);
			for (size_t i = 0; i < blockCount; ++i) {
				auto& v = samples[i];
				if (v.empty()) continue;
				const size_t k = (v.size() - 1) * 85 / 100;
				std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
				bg[i] = static_cast<float>(v[k]);
			}

			// 2) 3x3 平滑背景网格，避免块边界出现阶梯
			std::vector<float> smooth(blockCount, 0.f);
			for (int by = 0; by < bh; ++by) {
				for (int bx = 0; bx < bw; ++bx) {
					float acc = 0.f;
					int n = 0;
					for (int dy = -1; dy <= 1; ++dy) {
						for (int dx = -1; dx <= 1; ++dx) {
							const int nx = bx + dx;
							const int ny = by + dy;
							if (nx < 0 || nx >= bw || ny < 0 || ny >= bh) continue;
							acc += bg[static_cast<size_t>(ny) * static_cast<size_t>(bw) + static_cast<size_t>(nx)];
							++n;
						}
					}
					smooth[static_cast<size_t>(by) * static_cast<size_t>(bw) + static_cast<size_t>(bx)] =
						acc / static_cast<float>(n);
				}
			}

			// 目标亮度取背景网格的平均值：整体亮度不变，只把不均匀拉平
			float target = 0.f;
			for (float v : smooth) target += v;
			target /= static_cast<float>(blockCount);
			if (target < 1.f) return src.clone();  // 全黑图，没有可校正的信息

			// 3) 逐像素：插值出该处背景亮度 L，乘 gain = target / L
			ImageBuffer out(w, h, src.format());
			if (out.empty()) return {};

			for (int y = 0; y < h; ++y) {
				const uint8_t* s = src.row(y);
				uint8_t* d = out.row(y);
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
						return smooth[static_cast<size_t>(by) * static_cast<size_t>(bw) + static_cast<size_t>(bx)];
						};
					const float top = at(x0, y0) * (1.f - fx) + at(x1, y0) * fx;
					const float bottom = at(x0, y1) * (1.f - fx) + at(x1, y1) * fx;
					const float background = std::max(top * (1.f - fy) + bottom * fy, 1.f);
					const float gain = std::min(target / background, 4.f);  // 限制增益，避免把暗部噪声放大过头

					const uint8_t* sp = s + static_cast<size_t>(x) * static_cast<size_t>(ch);
					uint8_t* dp = d + static_cast<size_t>(x) * static_cast<size_t>(ch);
					if (ch >= 3) {
						dp[0] = clampByte(static_cast<float>(sp[0]) * gain);
						dp[1] = clampByte(static_cast<float>(sp[1]) * gain);
						dp[2] = clampByte(static_cast<float>(sp[2]) * gain);
						if (ch == 4) dp[3] = sp[3];  // alpha 不变
					}
					else {
						dp[0] = clampByte(static_cast<float>(sp[0]) * gain);
					}
				}
			}
			return out;
		}

		// 二值化：全局 Otsu 阈值。
		// 不是用平均亮度做阈值：文档图大部分是白纸，平均亮度会被纸带得偏高，
		// 阴影里的纸（亮度低于平均）会被整片判成黑。Otsu 则统计 0~255 直方图，
		// 找一个阈值，使“阈值以下（字）”和“阈值以上（纸）”两类的类间方差最大，
		// 也就是正好落在直方图的两个峰之间。
		ImageBuffer applyBinarize(const ImageBuffer& gray) {
			if (gray.empty() || gray.format() != PixelFormat::Gray8) return gray.clone();

			const int w = gray.width();
			const int h = gray.height();
			const int total = w * h;
			if (total <= 0) return gray.clone();

			int hist[256] = {};
			for (int y = 0; y < h; ++y) {
				const uint8_t* row = gray.row(y);
				for (int x = 0; x < w; ++x)
					++hist[row[x]];
			}

			double sumTotal = 0.0;  // 全部像素的亮度和
			for (int i = 0; i < 256; ++i)
				sumTotal += static_cast<double>(i) * hist[i];

			double sumBg = 0.0;     // 亮度 <= t 的像素（暗类，字）的亮度和
			int countBg = 0;        // 暗类像素个数
			double bestVariance = -1.0;
			int bestT = 127;

			for (int t = 0; t < 256; ++t) {
				countBg += hist[t];
				sumBg += static_cast<double>(t) * hist[t];

				const int countFg = total - countBg;  // 亮类（纸）像素个数
				if (countBg == 0 || countFg == 0) continue;

				const double meanBg = sumBg / countBg;
				const double meanFg = (sumTotal - sumBg) / countFg;
				const double diff = meanBg - meanFg;
				const double variance =
					static_cast<double>(countBg) * countFg * diff * diff;
				if (variance > bestVariance) {
					bestVariance = variance;
					bestT = t;
				}
			}

			ImageBuffer out(w, h, PixelFormat::Gray8);
			if (out.empty()) return {};
			for (int y = 0; y < h; ++y) {
				const uint8_t* srcRow = gray.row(y);
				uint8_t* dstRow = out.row(y);
				for (int x = 0; x < w; ++x)
					dstRow[x] = srcRow[x] > bestT ? 255 : 0;
			}
			return out;
		}

	}  // namespace

	ImageBuffer Scanner::postprocess(const ImageBuffer& corrected, const Options& option) {
		if (corrected.empty()) return {};

		// 注意：每一步都生成/返回独立缓冲（浅拷贝也安全，因为后续只在整图上新建输出）。
		// 顺序固定：阴影去除 → 灰度 → 二值化；每次调用都从原始矫正图重新走一遍，
		// 勾掉某个选项后结果不会被上一次处理影响。
		ImageBuffer cur = corrected;

		if (option.shadowRemoval) {
			cur = applyShadowRemoval(cur);
			if (cur.empty()) return {};
		}

		const bool needGray = option.mode == OutputMode::Gray || option.mode == OutputMode::Binarize;
		if (needGray && cur.format() != PixelFormat::Gray8) {
			cur = ops::Gray({ &cur });
			if (cur.empty()) return {};
		}

		if (option.mode == OutputMode::Binarize) {
			cur = applyBinarize(cur);
			if (cur.empty()) return {};
		}

		return cur;
	}

	void sortQuadCorners(Quad& quad) {
		std::array<size_t, 4> idx{ 0, 1, 2, 3 };
		double cx = 0.0, cy = 0.0;
		for (size_t i = 0; i < 4; ++i) {
			cx += quad.x[i];
			cy += quad.y[i];
		}
		cx *= 0.25;
		cy *= 0.25;

		// 按质心极角排序
		std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) {
			const double aa = std::atan2(static_cast<double>(quad.y[a]) - cy,
				static_cast<double>(quad.x[a]) - cx);
			const double ab = std::atan2(static_cast<double>(quad.y[b]) - cy,
				static_cast<double>(quad.x[b]) - cx);
			return aa < ab;
			});

		// 循环移位到 x+y 最小的点作为左上角
		int start = 0;
		double best = static_cast<double>(quad.x[idx[0]]) + quad.y[idx[0]];
		for (int i = 1; i < 4; ++i) {
			const double s = static_cast<double>(quad.x[idx[static_cast<size_t>(i)]]) +
				quad.y[idx[static_cast<size_t>(i)]];
			if (s < best) {
				best = s;
				start = i;
			}
		}

		std::array<float, 4> nx{}, ny{};
		for (int i = 0; i < 4; ++i) {
			const size_t k = idx[static_cast<size_t>((start + i) % 4)];
			nx[static_cast<size_t>(i)] = quad.x[k];
			ny[static_cast<size_t>(i)] = quad.y[k];
		}
		quad.x = nx;
		quad.y = ny;
	}

}  // namespace imgcore
