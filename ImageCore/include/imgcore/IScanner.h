#pragma once

#include <string>
#include <vector>

#include "imgcore/ImageBuffer.h"
#include "imgcore/Scanner.h"  // Quad / Options / TimingReport / NodeTiming

namespace imgcore {

	// Scanner 实现之间的公共接口（原手写实现 Scanner 与 OpenCV 实现 Scanner_CV 都满足这套方法）。
	// WinApp 只面向 IScanner 编程，底层用哪个实现由工厂决定。
	class IScanner {
	public:
		virtual ~IScanner() = default;

		// modelPath 默认按当前工作目录解析；WinApp 传入 applicationDirPath() + "/model/doc_unet.onnx"。
		virtual bool init(float downsampleRatio = 0.25f,
			const std::string& modelPath = "model/doc_unet.onnx") = 0;

		virtual Quad detect(const ImageBuffer& frame) = 0;

		virtual const ImageBuffer* lastEdges() const = 0;

		virtual void setDebugViews(bool enabled) = 0;

		virtual const ImageBuffer* lastComponentsView() const = 0;
		virtual const ImageBuffer* lastHullsView() const = 0;

		virtual const std::vector<Quad>& lastQuadCandidates() const = 0;

		virtual ImageBuffer correct(const ImageBuffer& frame, const Quad& quad, const Options& option) = 0;

		virtual ImageBuffer postprocess(const ImageBuffer& corrected, const Options& option) = 0;

		virtual TimingReport lastTimings() const = 0;
	};

}  // namespace imgcore
