cmake_minimum_required(VERSION 3.21)
project(ImageProcLib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 源文件统一用 UTF-8（无 BOM），否则 MSVC 在中文系统按 936 代码页读会截断中文注释
if(MSVC)
    add_compile_options(/utf-8)
endif()

# ---- 目录约定（参考 HYEngine）------------------------------------------------
#   bin/        生成的可执行文件 + 运行时依赖（windeployqt 拷过来的 Qt DLL）
#   libs/       生成的静态库，以及放外部预编译库（Bullet 那种只有 .lib 的）
#   ThirdParty/ 第三方源码（header-only 或需要一起编的，如 stb、Eigen）
#   build/      中间文件（.obj、.pdb 中间产物、CMake 缓存），可随时删
set(IMAGE_PROCLIB_ROOT ${CMAKE_SOURCE_DIR})
set(OUTPUT_BIN_DIR     ${IMAGE_PROCLIB_ROOT}/bin)
set(OUTPUT_LIB_DIR     ${IMAGE_PROCLIB_ROOT}/libs)
set(THIRDPARTY_DIR     ${IMAGE_PROCLIB_ROOT}/ThirdParty)
set(LIB_DIR     ${IMAGE_PROCLIB_ROOT}/libs)

# ---- OpenCV 导入目标（全局定义一次，子目录直接链接 OpenCV::world）------------
# 头文件在 ThirdParty/opencv2/，因此 include 根目录是 THIRDPARTY_DIR
# （代码里写 #include <opencv2/opencv.hpp>）。
# 官方 Windows 预编译包按配置分库：
#   Debug                          -> opencv_world4140d.lib
#   Release/RelWithDebInfo/MinSizeRel -> opencv_world4140.lib
if(NOT TARGET OpenCV::world)
    add_library(OpenCV::world UNKNOWN IMPORTED)
    set_target_properties(OpenCV::world PROPERTIES
        IMPORTED_CONFIGURATIONS "DEBUG;RELEASE"
        IMPORTED_LOCATION_DEBUG   "${LIB_DIR}/opencv_world4140d.lib"
        IMPORTED_LOCATION_RELEASE "${LIB_DIR}/opencv_world4140.lib"
        MAP_IMPORTED_CONFIG_RELWITHDEBINFO RELEASE
        MAP_IMPORTED_CONFIG_MINSIZEREL     RELEASE
        INTERFACE_INCLUDE_DIRECTORIES "${THIRDPARTY_DIR}"
    )
endif()

# 与 HYEngine 一致：Debug 产物加 _d 后缀，bin/ 和 libs/ 里 Debug/Release 不会互相覆盖
set(CMAKE_DEBUG_POSTFIX "_d")

# 多配置生成器（VS）默认会在输出目录后追加 Debug/Release 子目录；
# 逐个配置显式指定，保证产物直接落在 bin/ 和 libs/ 根下
foreach(_cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${_cfg} ${OUTPUT_BIN_DIR})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${_cfg} ${OUTPUT_LIB_DIR})
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${_cfg} ${OUTPUT_LIB_DIR})
endforeach()
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${OUTPUT_BIN_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${OUTPUT_LIB_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${OUTPUT_LIB_DIR})

add_subdirectory(ImageCore)
add_subdirectory(WinApp)
