add_library(ImageCore STATIC
    src/ImageBuffer.cpp
    src/ImageGraph.cpp
    src/Ops.cpp
    src/OnnxModel.cpp
    src/Scanner.cpp
    src/Scanner_CV.cpp
    src/ScannerFactory.cpp
)

set(ORT_ROOT "${THIRDPARTY_DIR}/onnxruntime")   # 或你实际放置路径

target_include_directories(ImageCore PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# 第三方源码（ThirdParty/）只给 core 的私有实现用，不传播给上层 App
target_include_directories(ImageCore PRIVATE
    ${THIRDPARTY_DIR}
    ${ORT_ROOT}
)

target_link_libraries(ImageCore PRIVATE
    "${LIB_DIR}/onnxruntime.lib"
)

# OpenCV：导入目标定义在根 CMakeLists.txt，Debug/Release 库由 CMake 按配置自动选择。
# PUBLIC 让 WinApp 也能直接用 <opencv2/...> 头文件（需要时）。
target_link_libraries(ImageCore PUBLIC
    OpenCV::world
)

if(MSVC)
    target_compile_options(ImageCore PRIVATE /W4)
endif()
