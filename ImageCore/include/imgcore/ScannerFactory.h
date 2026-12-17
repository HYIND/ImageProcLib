#pragma once

#include <memory>

#include "imgcore/IScanner.h"

namespace imgcore {

	// 可选的 Scanner 后端：
	//   Legacy -> 原手写实现（Scanner，Eigen + ImageGraph）
	//   OpenCV -> OpenCV 实现（Scanner_CV，正在逐步替换）
	enum class ScannerBackend {
		Legacy,
		OpenCV,
	};

	// 创建指定后端的 Scanner 实现；调用方拿到 unique_ptr<IScanner> 后调用 init()。
	std::unique_ptr<IScanner> createScanner(ScannerBackend backend);

	// 后端显示名（用于 UI / 日志）。
	const char* scannerBackendName(ScannerBackend backend);

	// 从环境变量 IMGCORE_SCANNER 读取默认后端：
	//   "cv" / "opencv"（不区分大小写）-> OpenCV
	//   其他/未设置                     -> Legacy
	ScannerBackend scannerBackendFromEnv();

}  // namespace imgcore
