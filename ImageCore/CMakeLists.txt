add_library(ImageCore STATIC
    src/ImageBuffer.cpp
    src/ImageGraph.cpp
    src/Ops.cpp
    src/OnnxModel.cpp
    src/Scanner.cpp
    src/Scanner_CV.cpp
    src/ScannerFactory.cpp
)

# 允许脱离根 CMakeLists 单独构建（例如 Android 侧 add_subdirectory(ImageCore)）
if(NOT DEFINED THIRDPARTY_DIR)
    get_filename_component(THIRDPARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ThirdParty" ABSOLUTE)
endif()
set(ORT_ROOT "${THIRDPARTY_DIR}/onnxruntime")

target_include_directories(ImageCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 第三方源码（ThirdParty/）只给 core 的私有实现用，不传播给上层 App
target_include_directories(ImageCore PRIVATE
    ${THIRDPARTY_DIR}
    ${ORT_ROOT}
)

target_compile_features(ImageCore PUBLIC cxx_std_20)

if(ANDROID)
    # ---- Android：OpenCV 官方 Android SDK（静态库） -------------------------
    # 目录约定：<ImageProcLib>/ThirdParty/opencv-android-sdk/sdk/native
    # 只保留 jni/include、abi-*、staticlibs/<abi>、3rdparty/libs/<abi> 即可，
    # 共享库 libs/、java/、samples/ 用不到（本项目在 C++ 里直接用 OpenCV）。
    if(NOT DEFINED OPENCV_ANDROID_SDK_DIR)
        set(OPENCV_ANDROID_SDK_DIR "${THIRDPARTY_DIR}/opencv-android-sdk")
    endif()

    # 官方 OpenCVConfig.cmake 用 ANDROID_NDK_ABI_NAME 选 abi-<name> 子目录，
    # 但 CMake 工具链不会定义它，所以显式用 ANDROID_ABI（arm64-v8a / x86_64）
    set(OpenCV_CONFIG_SUBDIR "/abi-${ANDROID_ABI}")
    find_package(OpenCV REQUIRED core imgproc
        PATHS "${OPENCV_ANDROID_SDK_DIR}/sdk/native/jni"
        NO_DEFAULT_PATH
        NO_CMAKE_FIND_ROOT_PATH   # Android 工具链默认只在 NDK sysroot 里找，这里要放行工程外的 SDK 路径
    )
    # ThirdParty/ 下还有一份 Windows 版 opencv2 头文件，Android 必须让 SDK 的 include 优先
    target_include_directories(ImageCore BEFORE PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(ImageCore PUBLIC ${OpenCV_LIBS})

    # ONNX Runtime：Android 用 AAR 解压出来的 libonnxruntime.so（放在 jniLibs 里随 APK 打包）
    if(NOT DEFINED IMGCORE_ANDROID_JNI_LIBS_DIR)
        set(IMGCORE_ANDROID_JNI_LIBS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../AndroidApp/app/src/main/jniLibs")
    endif()
    set(ORT_ANDROID_LIB "${IMGCORE_ANDROID_JNI_LIBS_DIR}/${ANDROID_ABI}/libonnxruntime.so")
    if(NOT EXISTS "${ORT_ANDROID_LIB}")
        message(FATAL_ERROR "找不到 ONNX Runtime Android 库: ${ORT_ANDROID_LIB}")
    endif()
    add_library(onnxruntime_android SHARED IMPORTED)
    set_target_properties(onnxruntime_android PROPERTIES
        IMPORTED_LOCATION "${ORT_ANDROID_LIB}"
    )
    target_link_libraries(ImageCore PRIVATE onnxruntime_android)
else()
    # ---- 桌面（Windows）：根 CMakeLists 定义的 OpenCV::world 与 libs/*.lib ----
    target_link_libraries(ImageCore PRIVATE
        "${LIB_DIR}/onnxruntime.lib"
    )
    target_link_libraries(ImageCore PUBLIC
        OpenCV::world
    )
endif()

if(MSVC)
    target_compile_options(ImageCore PRIVATE /W4)
endif()
