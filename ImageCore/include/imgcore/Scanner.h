#pragma once

#include <array>
#include <string>
#include <vector>

#include "imgcore/ImageBuffer.h"
#include "imgcore/ImageGraph.h"
#include "imgcore/OnnxModel.h"

namespace imgcore {

	// 四角顺序固定：左上、右上、右下、左下；坐标为图像像素坐标。
	struct Quad {
		std::array<float, 4> x{};
		std::array<float, 4> y{};
		float confidence = 0.f;
		float score = 0.f;    // 综合评分（置信度 + 归一化 quad/hull 面积 + 居中程度），detect 时填写
		float quadArea = 0.f;
		float hullArea = 0.f;
		bool valid = false;
	};

	// 将四角按 TL、TR、BR、BL 顺时针重新排序（用于手动拖动角点后保持与检测结果一致的顺序）。
	void sortQuadCorners(Quad& quad);

	enum class OutputMode {
		Color,
		Gray,
		Binarize,
	};

	struct Options {
		OutputMode mode = OutputMode::Color;
		bool shadowRemoval = false;
	};

	struct TimingReport {
		std::vector<NodeTiming> nodes;
		double totalMs = 0.0;
	};

	// 对外门面：App 只调这四个方法，不接触 ImageGraph / 算子细节。
	class Scanner {
	public:
		Scanner();

		// 建图 + compile，调用一次。modelPath 为 ONNX 模型路径（相对路径按当前工作目录解析）。
		bool init(float downsampleRatio = 0.25f, const std::string& modelPath = "model/doc_unet.onnx");

		// 对一帧做四角检测（M1 占位：跑降采样链拿耗时，返回内缩 10% 的默认四边形）。
		Quad detect(const ImageBuffer& frame);

		// 最近一次 detect() 实际使用的边缘图（Gray8、降采样后的小图）：
		// ONNX 可用时为模型 mask 经 Downsample2x（以及 makeMaskBoundary）的结果，
		// 兜底路径为原来的 Canny 边缘图。
		// 指针有效期到下一次 detect()/init()；未执行过或结果为空时返回 nullptr。
		const ImageBuffer* lastEdges() const;

		// 调试视图开关：打开后 detect() 会额外生成下面两张彩色小图（不改变检测结果）。
		void setDebugViews(bool enabled) { debugEnabled_ = enabled; }

		// 最近一次 detect() 的连通块着色图 / 凸包叠加图（RGB8、降采样后的小图）。
		// 仅在 setDebugViews(true) 后生成；指针有效期到下一次 detect()。
		const ImageBuffer* lastComponentsView() const;
		const ImageBuffer* lastHullsView() const;

		// 最近一次 detect() 中通过校验的候选四边形（按置信度 + 面积 + 居中程度综合评分降序，全分辨率坐标，0 号为最优）。
		// 仅在 setDebugViews(true) 后刷新；未生成时为空。
		const std::vector<Quad>& lastQuadCandidates() const { return debugQuads_; }

		// 按四角做透视矫正
		ImageBuffer correct(const ImageBuffer& frame, const Quad& quad, const Options& option);

		// 对已矫正的图做文档增强：固定顺序为 阴影去除（可选）→ 灰度（Gray/Binarize）→ 二值化（Binarize）。
		// 三个处理函数目前在 Scanner.cpp 内部留了占位，后续补具体算法。
		ImageBuffer postprocess(const ImageBuffer& corrected, const Options& option);

		TimingReport lastTimings() const { return last_; }

	private:
		ImageGraph detectGraph_;
		Handle cannyHandle_ = kInvalidHandle;  // detectGraph_ 里 Canny 节点的句柄
		float downsampleRatio_ = 0.25f;
		TimingReport last_;
		bool debugEnabled_ = false;
		ImageBuffer debugComponents_;
		ImageBuffer debugHulls_;
		ImageBuffer lastEdgesBuf_;   // 最近一次 detect() 实际使用的边缘图（Edge View 用）
		std::vector<Quad> debugQuads_;

		std::unique_ptr<OnnxModel> onnxModel_;
		bool onnxAvailable_ = false;
	};

}  // namespace imgcore
