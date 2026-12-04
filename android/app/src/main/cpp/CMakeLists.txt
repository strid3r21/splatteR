cmake_minimum_required(VERSION 3.22.1)
project(splatter_native C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Phone viewer: GPU-sorted Gaussian splats in a GLSurfaceView
add_library(splatviewer SHARED
    splat_renderer.cpp
    jni_viewer.cpp)
target_compile_options(splatviewer PRIVATE -O2 -Wall)
target_link_libraries(splatviewer GLESv3 log android)

# Quest viewer: the same renderer in an OpenXR immersive session (NativeActivity)
find_package(OpenXR REQUIRED CONFIG)
add_library(native_app_glue STATIC ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c)
target_include_directories(native_app_glue PUBLIC ${ANDROID_NDK}/sources/android/native_app_glue)
add_library(splatxr SHARED
    splat_renderer.cpp
    xr_main.cpp)
target_compile_options(splatxr PRIVATE -O2 -Wall)
set_target_properties(splatxr PROPERTIES LINK_FLAGS "-u ANativeActivity_onCreate")
target_link_libraries(splatxr native_app_glue OpenXR::openxr_loader EGL GLESv3 android log)
