#include "imgcore/ScannerFactory.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>

#include "imgcore/Scanner.h"
#include "imgcore/Scanner_CV.h"

namespace imgcore {

	namespace {

		// 把原 Scanner 包成 IScanner，避免为了切换实现去改 Scanner.h / Scanner.cpp。
		class LegacyScannerAdapter final : public IScanner {
		public:
			bool init(float downsampleRatio, const std::string& modelPath) override {
				return scanner_.init(downsampleRatio, modelPath);
			}
			Quad detect(const ImageBuffer& frame) override {
				return scanner_.detect(frame);
			}
			const ImageBuffer* lastEdges() const override {
				return scanner_.lastEdges();
			}
			void setDebugViews(bool enabled) override {
				scanner_.setDebugViews(enabled);
			}
			const ImageBuffer* lastComponentsView() const override {
				return scanner_.lastComponentsView();
			}
			const ImageBuffer* lastHullsView() const override {
				return scanner_.lastHullsView();
			}
			const std::vector<Quad>& lastQuadCandidates() const override {
				return scanner_.lastQuadCandidates();
			}
			ImageBuffer correct(const ImageBuffer& frame, const Quad& quad, const Options& option) override {
				return scanner_.correct(frame, quad, option);
			}
			ImageBuffer postprocess(const ImageBuffer& corrected, const Options& option) override {
				return scanner_.postprocess(corrected, option);
			}
			TimingReport lastTimings() const override {
				return scanner_.lastTimings();
			}

		private:
			Scanner scanner_;
		};

	}  // namespace

	std::unique_ptr<IScanner> createScanner(ScannerBackend backend) {
		switch (backend) {
		case ScannerBackend::OpenCV:
			return std::make_unique<Scanner_CV>();
		case ScannerBackend::Legacy:
		default:
			return std::make_unique<LegacyScannerAdapter>();
		}
	}

	const char* scannerBackendName(ScannerBackend backend) {
		switch (backend) {
		case ScannerBackend::OpenCV:
			return "OpenCV";
		case ScannerBackend::Legacy:
		default:
			return "Legacy";
		}
	}

	ScannerBackend scannerBackendFromEnv() {
		std::string name;
#if defined(_MSC_VER)
		char* value = nullptr;
		size_t len = 0;
		if (_dupenv_s(&value, &len, "IMGCORE_SCANNER") != 0 || !value) {
			return ScannerBackend::OpenCV;
		}
		name.assign(value);
		std::free(value);
#else
		const char* raw = std::getenv("IMGCORE_SCANNER");
		if (!raw || !*raw) return ScannerBackend::OpenCV;
		name.assign(raw);
#endif
		if (name.empty()) return ScannerBackend::OpenCV;

		std::transform(name.begin(), name.end(), name.begin(),
			[](unsigned char c) { return static_cast<char>(std::tolower(c)); });

		if (name == "cv" || name == "opencv") return ScannerBackend::OpenCV;
		if (name == "legacy") return ScannerBackend::Legacy;
		return ScannerBackend::OpenCV;
	}

}  // namespace imgcore
