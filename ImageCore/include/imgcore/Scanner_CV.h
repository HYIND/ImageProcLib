#pragma once

#include <memory>
#include <string>
#include <vector>

#include "imgcore/ImageBuffer.h"
#include "imgcore/IScanner.h"
#include "imgcore/OnnxModel.h"

namespace imgcore {

	// OpenCV 版 Scanner 骨架（与 Scanner 并存，不影响原实现）。
	// 接口尽量与 Scanner 对齐，内部逐步换成 cv::Mat + OpenCV 函数，
	// 方便按步骤实现、对照结果与耗时。
	//
	// 约定：
	//   - ImageBuffer 仍是模块对外的图像容器（与 WinApp / OnnxModel 的边界不变）。
	//   - Scanner_CV.cpp 内部用 cv::Mat 视图包装 ImageBuffer（零拷贝），
	//     注意 ImageBuffer 的 RGB8 是 RGB 顺序，而 OpenCV 习惯 BGR，
	//     视图本身不换通道，调用 cvtColor 等功能时要选对转换码（如 COLOR_RGB2GRAY）。
	class Scanner_CV : public IScanner {
	public:
		Scanner_CV();
		~Scanner_CV() override;

		Scanner_CV(const Scanner_CV&) = delete;
		Scanner_CV& operator=(const Scanner_CV&) = delete;

		// 初始化：重置计时/调试缓冲，加载 ONNX 模型（modelPath 默认 model/doc_unet.onnx）。
		bool init(float downsampleRatio = 0.25f,
			const std::string& modelPath = "model/doc_unet.onnx") override;

		// 检测主入口：每帧调用一次，返回最优四边形（全分辨率坐标）。
		// 当前为骨架：各步骤在 .cpp 里留了 TODO，返回无效 Quad。
		Quad detect(const ImageBuffer& frame) override;

		// ---- 调试/查询接口（与 Scanner 对齐）----

		// 最近一次 detect() 实际使用的边缘图（Gray8，降采样后的小图）。
		const ImageBuffer* lastEdges() const override;

		// 调试视图开关：打开后 detect() 额外生成连通块着色图 / 凸包叠加图。
		void setDebugViews(bool enabled) override { debugEnabled_ = enabled; }

		const ImageBuffer* lastComponentsView() const override;
		const ImageBuffer* lastHullsView() const override;

		const std::vector<Quad>& lastQuadCandidates() const override { return debugQuads_; }

		// 透视矫正：把 quad 四角拉正成矩形图。
		ImageBuffer correct(const ImageBuffer& frame, const Quad& quad, const Options& option) override;

		// 后处理：阴影去除（可选）→ 灰度 → 二值化。
		ImageBuffer postprocess(const ImageBuffer& corrected, const Options& option) override;

		TimingReport lastTimings() const override { return last_; }

	private:
		float downsampleRatio_ = 0.25f;
		TimingReport last_;
		bool debugEnabled_ = false;

		ImageBuffer lastEdgesBuf_;
		ImageBuffer debugComponents_;
		ImageBuffer debugHulls_;
		std::vector<Quad> debugQuads_;

		std::unique_ptr<OnnxModel> onnxModel_;
		bool onnxAvailable_ = false;
	};

}  // namespace imgcore
