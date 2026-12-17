find_package(Qt6 REQUIRED COMPONENTS Widgets Multimedia LinguistTools)

qt_standard_project_setup()

qt_add_executable(WinApp WIN32
    main.cpp
    mainwindow.h
    mainwindow.cpp
    detectworker.h
    detectworker.cpp
    capturedialog.h
    capturedialog.cpp
    videowidget.h
    videowidget.cpp
)

# 与 ImageCore 一致：Debug 加 _d 后缀（root 里的 CMAKE_DEBUG_POSTFIX 对 qt_add_executable 未生效）
set_target_properties(WinApp PROPERTIES DEBUG_POSTFIX "${CMAKE_DEBUG_POSTFIX}")

target_link_libraries(WinApp PRIVATE
    ImageCore
    Qt6::Widgets
    Qt6::Multimedia
)

qt_add_translations(TARGETS WinApp
    TS_FILES translations/scan_zh_CN.ts
)

# windeployqt：把 Qt 运行时拷到 exe 旁边，方便直接运行/调试
if(WIN32)
    get_filename_component(_qt_prefix "${Qt6_DIR}/../../.." ABSOLUTE)
    find_program(WINDEPLOYQT_EXE windeployqt HINTS "${_qt_prefix}/bin")
    if(WINDEPLOYQT_EXE)
        add_custom_command(TARGET WinApp POST_BUILD
            COMMAND "${WINDEPLOYQT_EXE}" --no-translations --no-opengl-sw --no-system-d3d-compiler "$<TARGET_FILE:WinApp>"
            COMMENT "Deploying Qt runtime with windeployqt"
            VERBATIM
        )
    endif()
endif()
