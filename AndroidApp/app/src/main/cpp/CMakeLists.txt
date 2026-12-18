# Gradle 的 Native 构建入口（Android Studio 打开 AndroidApp 时用到的顶层 CMakeLists）。
# 复用 ImageCore 的同一份 CMakeLists，和 Windows 的 WinApp 共享同一套 core 源码：
#   Windows: 根 CMakeLists -> add_subdirectory(ImageCore) + WinApp
#   Android: 本文件 -> add_subdirectory(ImageCore) + scanlab_jni（JNI 桥）
cmake_minimum_required(VERSION 3.22.1)

project("imageproclib" LANGUAGES CXX)

# ImageCore 源码里的 std::u8string（char8_t）需要 C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 当前文件在 <ImageProcLib>/AndroidApp/app/src/main/cpp，向上 5 级到 ImageProcLib 根目录
get_filename_component(IMAGE_PROCLIB_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)

# 根 CMakeLists（Windows/VS）里定义的目录变量，Android 侧在这里补齐
set(THIRDPARTY_DIR "${IMAGE_PROCLIB_ROOT}/ThirdParty")
# jniLibs 目录：libonnxruntime.so 按 ABI 放在 jniLibs/<abi>/ 下
set(IMGCORE_ANDROID_JNI_LIBS_DIR "${CMAKE_CURRENT_LIST_DIR}/../jniLibs")

add_subdirectory("${IMAGE_PROCLIB_ROOT}/ImageCore" "${CMAKE_CURRENT_BINARY_DIR}/ImageCore")

# JNI 桥：libscanlab_jni.so = jni_bridge.cpp + ImageCore（+ 静态链接的 OpenCV core/imgproc）
add_library(scanlab_jni SHARED jni_bridge.cpp)

target_link_libraries(scanlab_jni
    PRIVATE
        ImageCore
        android
        log
)
