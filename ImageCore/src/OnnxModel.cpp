#include "imgcore/OnnxModel.h"

#include <atomic>
#include <filesystem>
#include <mutex>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <onnxruntime_cxx_api.h>

namespace imgcore {

	namespace {

		// 输入路径按 UTF-8 解释，Windows 下 filesystem::path 内部是 wchar_t，恰好也是 ORT 需要的 ORTCHAR_T。
		std::filesystem::path toFsPath(const std::string& utf8Path) {
			return std::filesystem::path(std::u8string(utf8Path.begin(), utf8Path.end()));
		}

		const char* tensorElementTypeName(ONNXTensorElementDataType type) {
			switch (type) {
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return "float32";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE: return "float64";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: return "float16";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16: return "bfloat16";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8: return "int8";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return "uint8";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16: return "int16";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16: return "uint16";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return "int32";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32: return "uint32";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return "int64";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64: return "uint64";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL: return "bool";
			case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING: return "string";
			default: return "unknown";
			}
		}

		OnnxTensorInfo describeTensor(Ort::Session& session, bool isInput, size_t index,
			OrtAllocator* allocator) {
			Ort::AllocatedStringPtr name = isInput
				? session.GetInputNameAllocated(index, allocator)
				: session.GetOutputNameAllocated(index, allocator);

			OnnxTensorInfo info;
			info.name = name.get();

			const Ort::TypeInfo typeInfo = isInput
				? session.GetInputTypeInfo(index)
				: session.GetOutputTypeInfo(index);

			if (typeInfo.GetONNXType() == ONNX_TYPE_TENSOR) {
				const Ort::ConstTensorTypeAndShapeInfo tensorInfo = typeInfo.GetTensorTypeAndShapeInfo();
				info.type = tensorElementTypeName(tensorInfo.GetElementType());
				info.shape = tensorInfo.GetShape();
			}
			else {
				info.type = "<non-tensor>";
			}
			return info;
		}

#ifdef _WIN32
		// 创建 CUDA 会话前先探测运行库 DLL；缺失时直接跳过 CUDA，避免到 Run 阶段才报错。
		// 返回空串表示齐全，否则返回缺失的 DLL 名称。
		std::string probeCudaRuntime() {
			static const wchar_t* kRequired[] = {
				L"cudart64_13.dll",
				L"cublas64_13.dll",
				L"cublasLt64_13.dll",
				L"cudnn64_9.dll",
			};
			for (const wchar_t* name : kRequired) {
				if (GetModuleHandleW(name) != nullptr) continue;
				// 成功加载后保持引用不释放，后续 ORT 再 LoadLibrary 会直接命中已加载模块。
				if (LoadLibraryW(name) == nullptr) {
					std::string missing;
					for (const wchar_t* p = name; *p; ++p) missing.push_back(static_cast<char>(*p));
					return missing;
				}
			}
			return {};
		}
#endif

	}  // namespace

	struct OnnxModel::Impl {
		Ort::Env env{ ORT_LOGGING_LEVEL_WARNING, "imgcore" };
		Ort::Session session{ nullptr };

		std::string path;
		std::vector<OnnxTensorInfo> inputs;
		std::vector<OnnxTensorInfo> outputs;
		bool loaded = false;
		std::atomic<bool> usingCuda{ false };
		std::mutex mtx;

		void reset() {
			session = Ort::Session(nullptr);
			path.clear();
			inputs.clear();
			outputs.clear();
			loaded = false;
			usingCuda = false;
		}

		Ort::SessionOptions makeOptions(bool withCuda) const {
			Ort::SessionOptions opts;
			opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef _WIN32
			if (withCuda) {
				Ort::CUDAProviderOptions cuda;
				cuda.Update({
					{"device_id", "0"},
					{"arena_extend_strategy", "kSameAsRequested"},
					{"do_copy_in_default_stream", "1"},
					});
				opts.AppendExecutionProvider_CUDA_V2(*cuda);
			}
			else {
				opts.SetIntraOpNumThreads(4);   // 仅 CPU 回退时生效
			}
#else
			// Android 等非 Windows 平台：libonnxruntime.so 只有 CPU EP，不引用 CUDA 符号
			opts.SetIntraOpNumThreads(4);
#endif
			return opts;
		}

		bool runOnce(
			const std::vector<float>& input, const std::vector<int64_t>& inputShape,
			std::vector<float>& output, std::vector<int64_t>& outputShape,
			std::string& err)
		{
			try {
				const char* inNames[] = { inputs[0].name.c_str() };
				const char* outNames[] = { outputs[0].name.c_str() };

				size_t count = 1;
				for (int64_t d : inputShape) count *= static_cast<size_t>(d);

				Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
				Ort::Value inputTensor = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(input.data()), count, inputShape.data(), inputShape.size());

				auto results = session.Run(Ort::RunOptions{ nullptr }, inNames, &inputTensor, 1, outNames, 1);

				const auto info = results[0].GetTensorTypeAndShapeInfo();
				outputShape = info.GetShape();
				const float* data = results[0].GetTensorData<float>();
				output.assign(data, data + info.GetElementCount());  // 必须拷贝，results 出了作用域就释放
				return true;
			}
			catch (const std::exception& e) {
				err = e.what();
				return false;
			}
		}

		bool runwithcpu(
			const std::vector<float>& input, const std::vector<int64_t>& inputShape,
			std::vector<float>& output, std::vector<int64_t>& outputShape,
			std::string* error)
		{
			std::lock_guard<std::mutex> lock(mtx);
			if (!loaded || inputs.empty() || outputs.empty()) { if (error) *error = "模型未加载"; return false; }

			std::string firstError;
			if (runOnce(input, inputShape, output, outputShape, firstError)) return true;

			if (!usingCuda) {
				if (error) *error = firstError;
				return false;
			}

			// GPU 推理期失败（如运行库缺库、驱动异常、显存不足）→ 重建纯 CPU 会话并重试一次
			try {
				session = Ort::Session(env, toFsPath(path).c_str(), makeOptions(false));
				usingCuda = false;
			}
			catch (const std::exception& e) {
				if (error) *error = "CUDA 推理失败: " + firstError + "; 重建 CPU 会话失败: " + e.what();
				return false;
			}

			std::string secondError;
			if (runOnce(input, inputShape, output, outputShape, secondError)) {
				if (error) error->clear();
				return true;
			}
			if (error) *error = "CUDA 推理失败: " + firstError + "; 回退 CPU 后仍失败: " + secondError;
			return false;
		}
	};

	OnnxModel::OnnxModel() : impl_(std::make_unique<Impl>()) {}

	OnnxModel::~OnnxModel() = default;

	OnnxModel::OnnxModel(OnnxModel&&) noexcept = default;

	OnnxModel& OnnxModel::operator=(OnnxModel&&) noexcept = default;

	bool OnnxModel::load(const std::string& modelPath, std::string* error) {
		const auto fail = [error](std::string message) {
			if (error) *error = std::move(message);
			return false;
			};

		if (!impl_) impl_ = std::make_unique<Impl>();
		std::lock_guard<std::mutex> lock(impl_->mtx);
		impl_->reset();

		if (modelPath.empty()) {
			return fail("模型路径为空");
		}

		const std::filesystem::path fsPath = toFsPath(modelPath);
		std::error_code ec;
		if (!std::filesystem::exists(fsPath, ec)) {
			return fail("模型文件不存在: " + modelPath);
		}
		if (!std::filesystem::is_regular_file(fsPath, ec)) {
			return fail("模型路径不是文件: " + modelPath);
		}

		try {
			// 先检查 CUDA 运行库（cudart / cuBLAS / cuDNN）。缺任何一项都直接用 CPU 会话，
			// 避免 CUDA 会话能建起来、跑到 Conv 才因缺 cuDNN 失败。
			bool cudaReady = false;
#ifdef _WIN32
			cudaReady = probeCudaRuntime().empty();
#endif
			impl_->usingCuda = false;
			if (cudaReady) {
				try {
					impl_->session = Ort::Session(impl_->env, fsPath.c_str(), impl_->makeOptions(true));
					impl_->usingCuda = true;
				}
				catch (const std::exception&) {
					// CUDA 初始化失败（驱动/显存等）→ 回退 CPU
					impl_->usingCuda = false;
				}
			}
			if (!impl_->usingCuda) {
				impl_->session = Ort::Session(impl_->env, fsPath.c_str(), impl_->makeOptions(false));
			}

			Ort::AllocatorWithDefaultOptions allocator;
			const size_t inputCount = impl_->session.GetInputCount();
			const size_t outputCount = impl_->session.GetOutputCount();

			std::vector<OnnxTensorInfo> inputs;
			std::vector<OnnxTensorInfo> outputs;
			inputs.reserve(inputCount);
			outputs.reserve(outputCount);
			for (size_t i = 0; i < inputCount; ++i) {
				inputs.push_back(describeTensor(impl_->session, true, i, allocator));
			}
			for (size_t i = 0; i < outputCount; ++i) {
				outputs.push_back(describeTensor(impl_->session, false, i, allocator));
			}

			impl_->path = modelPath;
			impl_->inputs = std::move(inputs);
			impl_->outputs = std::move(outputs);
			impl_->loaded = true;
			return true;
		}
		catch (const Ort::Exception& e) {
			impl_->reset();
			return fail(std::string("创建 ONNX 会话失败: ") + e.what());
		}
		catch (const std::exception& e) {
			impl_->reset();
			return fail(std::string("读取模型失败: ") + e.what());
		}
	}

	void OnnxModel::unload() {
		if (impl_) {
			std::lock_guard<std::mutex> lock(impl_->mtx);
			impl_->reset();
		}
	}

	bool OnnxModel::isLoaded() const noexcept {
		return impl_ && impl_->loaded;
	}

	bool OnnxModel::usingCuda() const noexcept {
		return impl_ && impl_->usingCuda;
	}

	const std::string& OnnxModel::path() const {
		static const std::string kEmpty;
		return impl_ ? impl_->path : kEmpty;
	}

	bool OnnxModel::GetMask(const ImageBuffer& inputImage, ImageBuffer& outputImage, std::string* error)
	{
		const auto fail = [error](std::string message) {
			if (error) *error = std::move(message);
			return false;
			};

		if (!isLoaded()) { return fail("模型未加载"); }
		if (inputImage.empty()) { return fail("输入图像为空"); }
		if (inputImage.channels() < 3) { return fail("输入图像通道数应至少为3"); }

		int width = inputImage.width();
		int height = inputImage.height();
		int channels = inputImage.channels();

		static constexpr float kMean[3] = { 0.485f, 0.456f, 0.406f };
		static constexpr float kStd[3] = { 0.229f, 0.224f, 0.225f };

		try
		{
			const size_t plane = static_cast<size_t>(width) * static_cast<size_t>(height);
			std::vector<float> input(3 * plane);
			std::vector<int64_t> inputShape = { 1, 3, height, width };  // NCHW
			std::vector<float> output;
			std::vector<int64_t> outputShape;

			for (int y = 0; y < height; ++y) {
				const uint8_t* row = inputImage.row(y);
				for (int x = 0; x < width; ++x) {
					const uint8_t* pixel = row + static_cast<size_t>(x) * static_cast<size_t>(channels);
					const float px[3] = { pixel[0] / 255.0f, pixel[1] / 255.0f, pixel[2] / 255.0f };
					const size_t offset = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x);
					for (int c = 0; c < 3; ++c)
						input[static_cast<size_t>(c) * plane + offset] = (px[c] - kMean[c]) / kStd[c];
				}
			}

			if (!impl_->runwithcpu(input, inputShape, output, outputShape, error))
				return false;

			if (outputShape.size() < 4 || outputShape[1] < 2 ||
				outputShape[2] != height || outputShape[3] != width)
				return fail("模型推理结果未知错误");

			if (outputImage.width() != width || outputImage.height() != height || outputImage.format() != PixelFormat::Gray8)
				outputImage = ImageBuffer(width, height, PixelFormat::Gray8);

			const float* bg = output.data();
			const float* paper = output.data() + plane;
			for (int y = 0; y < height; ++y) {
				uint8_t* maskRow = outputImage.row(y);
				const size_t rowOffset = static_cast<size_t>(y) * static_cast<size_t>(width);
				for (int x = 0; x < width; ++x)
					maskRow[x] = (paper[rowOffset + x] > bg[rowOffset + x]) ? 255 : 0;
			}
			return true;
		}
		catch (const std::exception& e)
		{
			if (error) *error = e.what();
			return false;
		}
	}

}  // namespace imgcore
