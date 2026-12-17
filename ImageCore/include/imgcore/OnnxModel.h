#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "imgcore/ImageBuffer.h"

namespace imgcore {

	// ONNX 张量元信息（从模型文件读取，用于校验输入输出和后续推理）。
	struct OnnxTensorInfo {
		std::string name;
		std::vector<int64_t> shape;  // 动态维为 -1
		std::string type;            // float32 / int64 / ...
	};

	class OnnxModel {
	public:
		OnnxModel();
		~OnnxModel();

		OnnxModel(OnnxModel&&) noexcept;
		OnnxModel& operator=(OnnxModel&&) noexcept;
		OnnxModel(const OnnxModel&) = delete;
		OnnxModel& operator=(const OnnxModel&) = delete;

		// 从指定路径读取 ONNX 模型并创建推理会话。
		// 相对路径按当前工作目录解析（如 "model/doc_unet.onnx"），也可以是绝对路径；UTF-8 编码。
		// 成功返回 true；失败返回 false，并在 error 非空时写入原因。
		bool load(const std::string& modelPath, std::string* error = nullptr);

		// 释放会话和元信息，回到未加载状态。
		void unload();

		bool isLoaded() const noexcept;

		// 当前会话是否使用 CUDA 执行。CUDA 运行库缺失或运行期失败并回退 CPU 后为 false。
		bool usingCuda() const noexcept;

		// 最近一次成功 load 的路径（未加载时为空）。
		const std::string& path() const;

		// 输入RGB8图像，输出Mask结果，Mask{0 = background，255 = paper}
		bool GetMask(const ImageBuffer& inputImage, ImageBuffer& outputImage, std::string* error = nullptr);

	private:
		struct Impl;
		std::unique_ptr<Impl> impl_;
	};

}  // namespace imgcore
