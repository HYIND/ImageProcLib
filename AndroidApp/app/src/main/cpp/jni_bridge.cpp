// JNI 桥：把 ImageCore（C++）暴露给 Java 侧的 NativeScanner。
// JNI 函数名严格对应 com.hyind.imageproclib.NativeScanner 的 native 方法。
// 约定：C++ 异常不允许跨 JNI 边界（会直接 terminate），每个入口都 try/catch 后
//       用返回值 + logcat（tag: ScanLab）报告失败。
#include <jni.h>

#include <android/log.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/core/version.hpp>

#include "imgcore/ScannerFactory.h"

namespace {

    constexpr const char* kLogTag = "ScanLab";

    // Java String -> UTF-8 std::string（GetStringUTFChars 返回的 modified UTF-8 对
    // 常规路径字符与标准 UTF-8 一致，不含 \0 的路径可以安全使用）
    std::string toUtf8(JNIEnv* env, jstring s) {
        if (!s) return {};
        const char* chars = env->GetStringUTFChars(s, nullptr);
        if (!chars) return {};
        std::string out(chars);
        env->ReleaseStringUTFChars(s, chars);
        return out;
    }

    // 句柄就是 imgcore::IScanner*；0 表示无效句柄
    imgcore::IScanner* scannerFromHandle(jlong handle) {
        return reinterpret_cast<imgcore::IScanner*>(static_cast<intptr_t>(handle));
    }

    jlong handleFromScanner(imgcore::IScanner* scanner) {
        return static_cast<jlong>(reinterpret_cast<intptr_t>(scanner));
    }

    double elapsedMs(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }

    // 根据最近一次 detect() 的耗时节点判断实际走的检测路径：
    //   出现 "Canny"  -> 走了 Canny 兜底（模型未加载或 ONNX 推理/生成边界失败）
    //   出现 "ONNX"/"MaskEdge" 且无 "Canny" -> 走了 ONNX 分割路径
    const char* detectPathName(const imgcore::IScanner* scanner) {
        if (!scanner) return "unknown";
        const imgcore::TimingReport report = scanner->lastTimings();
        bool usedOnnx = false;
        bool usedCanny = false;
        for (const auto& node : report.nodes) {
            if (node.name == "Canny") usedCanny = true;
            else if (node.name == "ONNX" || node.name == "MaskEdge") usedOnnx = true;
        }
        if (usedCanny) return usedOnnx ? "Canny(ONNX-failed)" : "Canny";
        if (usedOnnx) return "ONNX";
        return "none";
    }

    // Java int[]（Bitmap.getPixels 得到的 ARGB_8888，每像素 0xAARRGGBB）-> ImageBuffer RGB8。
    // ImageBuffer 按行 64 字节对齐，所以必须逐行写 out.row(y)，不能假设连续 stride。
    bool imageBufferFromArgb(JNIEnv* env, jintArray argb, jint width, jint height,
                             imgcore::ImageBuffer& out) {
        if (!argb || width <= 0 || height <= 0) return false;
        const jlong count = static_cast<jlong>(width) * static_cast<jlong>(height);
        if (static_cast<jlong>(env->GetArrayLength(argb)) < count) return false;

        out.allocate(width, height, imgcore::PixelFormat::RGB8);

        jint* pixels = env->GetIntArrayElements(argb, nullptr);
        if (!pixels) return false;
        for (jint y = 0; y < height; ++y) {
            const jint* src = pixels + static_cast<jsize>(y) * width;
            uint8_t* dst = out.row(y);
            for (jint x = 0; x < width; ++x) {
                const jint p = src[x];
                dst[x * 3 + 0] = static_cast<uint8_t>((p >> 16) & 0xFF);  // R
                dst[x * 3 + 1] = static_cast<uint8_t>((p >> 8) & 0xFF);   // G
                dst[x * 3 + 2] = static_cast<uint8_t>(p & 0xFF);          // B
            }
        }
        env->ReleaseIntArrayElements(argb, pixels, JNI_ABORT);
        return true;
    }

    // ImageBuffer（Gray8 / RGB8 / RGBA8）-> Java int[]（ARGB_8888，alpha 固定 0xFF）
    jintArray argbFromImageBuffer(JNIEnv* env, const imgcore::ImageBuffer& img) {
        const jint w = img.width();
        const jint h = img.height();
        const jlong count64 = static_cast<jlong>(w) * static_cast<jlong>(h);
        if (w <= 0 || h <= 0 || count64 > 0x7FFFFFFFLL) return nullptr;

        const jsize count = static_cast<jsize>(count64);
        std::vector<jint> pixels(static_cast<size_t>(count));
        const int channels = img.channels();  // Gray8=1, RGB8=3, RGBA8=4
        for (jint y = 0; y < h; ++y) {
            const uint8_t* src = img.row(y);
            jint* dst = pixels.data() + static_cast<size_t>(y) * w;
            for (jint x = 0; x < w; ++x) {
                jint r, g, b;
                if (channels == 1) {
                    r = g = b = src[x];
                }
                else if (channels == 3) {
                    r = src[x * 3 + 0];
                    g = src[x * 3 + 1];
                    b = src[x * 3 + 2];
                }
                else {
                    r = src[x * 4 + 0];
                    g = src[x * 4 + 1];
                    b = src[x * 4 + 2];
                }
                dst[x] = static_cast<jint>(0xFF000000u) | (r << 16) | (g << 8) | b;
            }
        }

        jintArray result = env->NewIntArray(count);
        if (!result) return nullptr;
        env->SetIntArrayRegion(result, 0, count, pixels.data());
        if (env->ExceptionCheck()) return nullptr;  // 异常保持挂起，Java 侧会收到
        return result;
    }

    // Java float[] 四角（TL, TR, BR, BL 的 x,y）-> imgcore::Quad，
    // 做边界裁剪 + 凸性/面积校验，拒绝退化或自交四边形（与 DocumentEnhancer 的校验一致）。
    bool quadFromJava(JNIEnv* env, jfloatArray jquad, jint width, jint height, imgcore::Quad& q) {
        if (!jquad || env->GetArrayLength(jquad) < 8) return false;
        jfloat pts[8] = {};
        env->GetFloatArrayRegion(jquad, 0, 8, pts);
        if (env->ExceptionCheck()) return false;

        const float maxX = static_cast<float>(width - 1);
        const float maxY = static_cast<float>(height - 1);
        for (int i = 0; i < 4; ++i) {
            const float x = pts[i * 2];
            const float y = pts[i * 2 + 1];
            if (!std::isfinite(x) || !std::isfinite(y)) return false;
            q.x[i] = std::clamp(x, 0.f, maxX);
            q.y[i] = std::clamp(y, 0.f, maxY);
        }

        // 图像坐标 y 向下，TL->TR->BR->BL 为顺时针，四个相邻叉积都应恒正
        for (int i = 0; i < 4; ++i) {
            const int a = i;
            const int b = (i + 1) % 4;
            const int c = (i + 2) % 4;
            const float cross =
                (q.x[b] - q.x[a]) * (q.y[c] - q.y[b]) -
                (q.y[b] - q.y[a]) * (q.x[c] - q.x[b]);
            if (!(cross > 1e-3f)) return false;
        }

        double area2 = 0.0;
        for (int i = 0; i < 4; ++i) {
            const int j = (i + 1) % 4;
            area2 += static_cast<double>(q.x[i]) * q.y[j] - static_cast<double>(q.x[j]) * q.y[i];
        }
        if (std::abs(area2) * 0.5 < 64.0) return false;

        q.valid = true;
        q.confidence = 1.f;
        return true;
    }

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativeCoreInfo(JNIEnv* env, jclass /*clazz*/) {
    // 真正调用一次 ImageCore 的工厂，确保 Scanner_CV.o 与 OpenCV 符号被链接器拉进来
    const auto scanner = imgcore::createScanner(imgcore::ScannerBackend::OpenCV);

    // 真正执行一次 OpenCV 算法，确认静态链接的 OpenCV 在设备上能正常运行
    cv::Mat tiny(16, 16, CV_8UC3, cv::Scalar(255, 255, 255));
    cv::Mat gray;
    cv::cvtColor(tiny, gray, cv::COLOR_RGB2GRAY);

    std::string info = "ImageCore/";
    info += imgcore::scannerBackendName(imgcore::ScannerBackend::OpenCV);
    info += scanner ? " + OpenCV " : " (create failed) + OpenCV ";
    info += CV_VERSION;
    info += " (cv ok, gray=" + std::to_string(static_cast<int>(cv::mean(gray)[0])) + ")";
    return env->NewStringUTF(info.c_str());
}

// 创建 Scanner 对象（OpenCV 后端），不加载模型；返回句柄，0 表示失败。
// 模型加载/参数设置在 nativeInit 里完成。
extern "C" JNIEXPORT jlong JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativeCreate(JNIEnv* /*env*/, jclass /*clazz*/) {
    try {
        std::unique_ptr<imgcore::IScanner> scanner =
            imgcore::createScanner(imgcore::ScannerBackend::OpenCV);
        if (!scanner) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativeCreate: createScanner returned null");
            return 0;
        }
        const jlong handle = handleFromScanner(scanner.release());
        __android_log_print(ANDROID_LOG_INFO, kLogTag,
            "nativeCreate: handle=0x%llx", static_cast<unsigned long long>(handle));
        return handle;
    }
    catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeCreate failed: %s", e.what());
    }
    catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeCreate failed: unknown exception");
    }
    return 0;
}

// 初始化 Scanner：downsampleRatio 为检测降采样比例（默认 0.25），
// modelPath 为 ONNX 模型文件绝对路径（模型不可用时 core 仍会退回 Canny 检测路径）。
// 返回 true 表示初始化流程成功；handle 无效或异常时返回 false。
extern "C" JNIEXPORT jboolean JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativeInit(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jstring modelPath, jfloat downsampleRatio) {

    imgcore::IScanner* scanner = scannerFromHandle(handle);
    if (!scanner) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeInit: invalid handle=0x%llx", static_cast<unsigned long long>(handle));
        return JNI_FALSE;
    }

    const std::string path = toUtf8(env, modelPath);

    float ratio = static_cast<float>(downsampleRatio);
    if (!(ratio > 0.f && ratio <= 1.f)) {
        __android_log_print(ANDROID_LOG_WARN, kLogTag,
            "nativeInit: invalid downsampleRatio=%f, fallback to 0.25", static_cast<double>(ratio));
        ratio = 0.25f;
    }

    std::error_code ec;
    const bool modelExists = !path.empty()
        && std::filesystem::is_regular_file(std::filesystem::path(path), ec);

    const auto t0 = std::chrono::steady_clock::now();
    try {
        const bool ok = scanner->init(ratio, path);
        __android_log_print(ok ? ANDROID_LOG_INFO : ANDROID_LOG_ERROR, kLogTag,
            "nativeInit: ok=%s ratio=%.3f modelExists=%s model=%s cost=%.1fms",
            ok ? "true" : "false", static_cast<double>(ratio),
            modelExists ? "true" : "false", path.c_str(), elapsedMs(t0));
        return ok ? JNI_TRUE : JNI_FALSE;
    }
    catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeInit failed: %s (model=%s cost=%.1fms)", e.what(), path.c_str(), elapsedMs(t0));
    }
    catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeInit failed: unknown exception (model=%s cost=%.1fms)", path.c_str(), elapsedMs(t0));
    }
    return JNI_FALSE;
}

// 四角检测：输入 ARGB_8888 像素 + 宽高，返回 float[9] = TL/TR/BR/BL 的 x,y + confidence。
// 输入无效、handle 无效或未检测到有效四边形时返回 null。
// 注意：耗时较长（ONNX 推理 + OpenCV 拟合），应放在后台线程调用。
extern "C" JNIEXPORT jfloatArray JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativeDetect(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jintArray argb, jint width, jint height) {

    imgcore::IScanner* scanner = scannerFromHandle(handle);
    if (!scanner) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeDetect: invalid handle=0x%llx", static_cast<unsigned long long>(handle));
        return nullptr;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        imgcore::ImageBuffer frame;
        if (!imageBufferFromArgb(env, argb, width, height, frame)) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativeDetect: invalid input (size=%dx%d)", width, height);
            return nullptr;
        }

        const imgcore::Quad q = scanner->detect(frame);
        const char* path = detectPathName(scanner);
        if (!q.valid) {
            __android_log_print(ANDROID_LOG_INFO, kLogTag,
                "nativeDetect: valid=false path=%s cost=%.1fms", path, elapsedMs(t0));
            return nullptr;
        }

        jfloat out[9] = {
            q.x[0], q.y[0],
            q.x[1], q.y[1],
            q.x[2], q.y[2],
            q.x[3], q.y[3],
            q.confidence,
        };
        jfloatArray result = env->NewFloatArray(9);
        if (!result) return nullptr;
        env->SetFloatArrayRegion(result, 0, 9, out);
        if (env->ExceptionCheck()) return nullptr;

        __android_log_print(ANDROID_LOG_INFO, kLogTag,
            "nativeDetect: path=%s q=(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f)(%.1f,%.1f) conf=%.3f cost=%.1fms",
            path,
            static_cast<double>(out[0]), static_cast<double>(out[1]),
            static_cast<double>(out[2]), static_cast<double>(out[3]),
            static_cast<double>(out[4]), static_cast<double>(out[5]),
            static_cast<double>(out[6]), static_cast<double>(out[7]),
            static_cast<double>(out[8]), elapsedMs(t0));
        return result;
    }
    catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeDetect failed: %s (cost=%.1fms)", e.what(), elapsedMs(t0));
    }
    catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeDetect failed: unknown exception (cost=%.1fms)", elapsedMs(t0));
    }
    return nullptr;
}

// 透视矫正：输入 ARGB_8888 像素 + 宽高 + 四角（float[8]，TL/TR/BR/BL），
// 返回矫正后的 ARGB_8888 像素；输出尺寸写入 outSize[0]=宽, outSize[1]=高（由 core 按四角边长计算）。
// 失败（handle/输入/四边形无效、内部为空）返回 null，outSize 不被修改。
extern "C" JNIEXPORT jintArray JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativeCorrect(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jintArray argb, jint width, jint height,
    jfloatArray quad, jintArray outSize) {

    imgcore::IScanner* scanner = scannerFromHandle(handle);
    if (!scanner) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeCorrect: invalid handle=0x%llx", static_cast<unsigned long long>(handle));
        return nullptr;
    }
    if (!outSize || env->GetArrayLength(outSize) < 2) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeCorrect: outSize must be int[2]");
        return nullptr;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        imgcore::ImageBuffer frame;
        if (!imageBufferFromArgb(env, argb, width, height, frame)) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativeCorrect: invalid input (size=%dx%d)", width, height);
            return nullptr;
        }

        imgcore::Quad q;
        if (!quadFromJava(env, quad, width, height, q)) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativeCorrect: invalid quad (not convex/degenerate/out of range)");
            return nullptr;
        }

        // Scanner_CV::correct 当前不使用 Options，传默认值即可
        imgcore::Options option;
        option.mode = imgcore::OutputMode::Color;
        option.shadowRemoval = false;

        const imgcore::ImageBuffer corrected = scanner->correct(frame, q, option);
        if (corrected.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeCorrect: empty result");
            return nullptr;
        }

        const jint size[2] = {
            static_cast<jint>(corrected.width()),
            static_cast<jint>(corrected.height()),
        };
        env->SetIntArrayRegion(outSize, 0, 2, size);
        if (env->ExceptionCheck()) return nullptr;

        jintArray result = argbFromImageBuffer(env, corrected);
        if (!result) return nullptr;

        __android_log_print(ANDROID_LOG_INFO, kLogTag,
            "nativeCorrect: out=%dx%d cost=%.1fms", size[0], size[1], elapsedMs(t0));
        return result;
    }
    catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeCorrect failed: %s (cost=%.1fms)", e.what(), elapsedMs(t0));
    }
    catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativeCorrect failed: unknown exception (cost=%.1fms)", elapsedMs(t0));
    }
    return nullptr;
}

// 文档增强（后处理）：输入矫正后的 ARGB_8888 像素 + 宽高 + 选项，
// 返回处理后的 ARGB_8888 像素（尺寸不变）。固定顺序：去阴影（可选）→ 灰度 → 二值化。
// mode：0=Color（原图）, 1=Gray（灰度）, 2=Binarize（二值化）；非法 mode 返回 null。
// 失败（handle/输入无效、mode 非法、内部为空）返回 null。
extern "C" JNIEXPORT jintArray JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativePostprocess(
    JNIEnv* env, jclass /*clazz*/, jlong handle, jintArray argb, jint width, jint height,
    jboolean shadowRemoval, jint mode) {

    imgcore::IScanner* scanner = scannerFromHandle(handle);
    if (!scanner) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativePostprocess: invalid handle=0x%llx", static_cast<unsigned long long>(handle));
        return nullptr;
    }

    imgcore::Options option;
    option.shadowRemoval = (shadowRemoval == JNI_TRUE);
    switch (mode) {
        case 0: option.mode = imgcore::OutputMode::Color; break;
        case 1: option.mode = imgcore::OutputMode::Gray; break;
        case 2: option.mode = imgcore::OutputMode::Binarize; break;
        default:
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativePostprocess: invalid mode=%d (expect 0/1/2)", static_cast<int>(mode));
            return nullptr;
    }

    const auto t0 = std::chrono::steady_clock::now();
    try {
        imgcore::ImageBuffer frame;
        if (!imageBufferFromArgb(env, argb, width, height, frame)) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativePostprocess: invalid input (size=%dx%d)", width, height);
            return nullptr;
        }

        const imgcore::ImageBuffer processed = scanner->postprocess(frame, option);
        if (processed.empty()) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativePostprocess: empty result");
            return nullptr;
        }

        jintArray result = argbFromImageBuffer(env, processed);
        if (!result) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                "nativePostprocess: convert result to ARGB failed");
            return nullptr;
        }

        __android_log_print(ANDROID_LOG_INFO, kLogTag,
            "nativePostprocess: in=%dx%d out=%dx%d shadow=%s mode=%d cost=%.1fms",
            static_cast<int>(width), static_cast<int>(height),
            processed.width(), processed.height(),
            option.shadowRemoval ? "true" : "false", static_cast<int>(mode), elapsedMs(t0));
        return result;
    }
    catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativePostprocess failed: %s (cost=%.1fms)", e.what(), elapsedMs(t0));
    }
    catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
            "nativePostprocess failed: unknown exception (cost=%.1fms)", elapsedMs(t0));
    }
    return nullptr;
}

// 释放 nativeCreate 创建的 Scanner；handle 为 0 时安全忽略。
// 必须与 nativeCreate 一一配对（Java 侧由 NativeScanner.close() 调用）。
extern "C" JNIEXPORT void JNICALL
Java_com_hyind_imageproclib_NativeScanner_nativeRelease(
    JNIEnv* /*env*/, jclass /*clazz*/, jlong handle) {

    if (handle == 0) return;
    try {
        delete scannerFromHandle(handle);
        __android_log_print(ANDROID_LOG_INFO, kLogTag,
            "nativeRelease: handle=0x%llx", static_cast<unsigned long long>(handle));
    }
    catch (const std::exception& e) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeRelease failed: %s", e.what());
    }
    catch (...) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag, "nativeRelease failed: unknown exception");
    }
}
