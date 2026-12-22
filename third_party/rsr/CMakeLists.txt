cmake_minimum_required(VERSION 3.24)

# Windows 上 CMake 的 HIP 语言不受支持（AMD 官方文档：CMake HIP Language -> Unsupported），
# 所以 Windows 请用 scripts/build.ps1（直接调用 hipcc）。本文件只服务 Linux/ROCm。
if(WIN32)
    message(FATAL_ERROR "Windows 请使用 scripts/build.ps1（CMake 的 HIP 语言在 Windows 不受支持）")
endif()

project(rsr LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# RX 9070 XT = gfx1201；RX 9060 = gfx1200；RX 7900 = gfx1100
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "AMD GPU target")
endif()

find_package(hip REQUIRED)
find_package(rocblas REQUIRED)

add_executable(rsr
    src/main.hip
    src/gpu.hip
    src/kernels.hip
    src/conv.hip
    src/model.hip
    src/model_spec.cpp
    src/safetensors.cpp
    src/video.cpp)

target_include_directories(rsr PRIVATE src)
target_link_libraries(rsr PRIVATE hip::device roc::rocblas)
