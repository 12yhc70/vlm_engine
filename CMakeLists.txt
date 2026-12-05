cmake_minimum_required(VERSION 3.24)

# 锁定 RTX 4060 (Ada Lovelace, SM 8.9)，放在 project() 之前使 NVCC 检测阶段即生效
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89)
endif()

# Windows 便携版 CUDA 12.9 自动探测（迁移至 WSL2/Linux 时自动跳过，不影响跨平台）
if(WIN32 AND EXISTS "D:/TRT/CUDA/bin/nvcc.exe")
    if(NOT DEFINED CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
        set(CMAKE_CUDA_COMPILER "D:/TRT/CUDA/bin/nvcc.exe")
    endif()
    if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDA_PATH})
        set(CUDAToolkit_ROOT "D:/TRT/CUDA")
    endif()
endif()

project(vlm_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# 查找 CUDA Toolkit
find_package(CUDAToolkit REQUIRED)

# 指定 TensorRT 根目录（编译时可通过 -DTENSORRT_ROOT=... 覆盖）
set(TENSORRT_ROOT "D:/TRT/TensorRT-10.13.3.9" CACHE PATH "Path to TensorRT root directory")

find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TENSORRT_ROOT}/include
)

# Windows 下 TRT 10 库名为 nvinfer_10.lib，Linux 下为 libnvinfer.so
find_library(TENSORRT_LIB
    NAMES nvinfer_10 nvinfer
    HINTS ${TENSORRT_ROOT}/lib
)
find_library(TENSORRT_ONNX_LIB
    NAMES nvonnxparser_10 nvonnxparser
    HINTS ${TENSORRT_ROOT}/lib
)

if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIB OR NOT TENSORRT_ONNX_LIB)
    message(FATAL_ERROR "TensorRT not found! Check -DTENSORRT_ROOT=${TENSORRT_ROOT}")
endif()

message(STATUS "CUDA Version      : ${CUDAToolkit_VERSION}")
message(STATUS "TensorRT Include  : ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT Lib      : ${TENSORRT_LIB}")
message(STATUS "TensorRT ONNX Lib : ${TENSORRT_ONNX_LIB}")

# 编译选项（统一跨平台告警与 UTF-8 源码编码；每个生成器表达式独立加引号防止空格拆分报错）
if(MSVC)
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:/utf-8>"
        "$<$<COMPILE_LANGUAGE:CXX>:/W3>"
        "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>"
    )
else()
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-O3>")
endif()

# 公共头文件接口库
add_library(vlm_common INTERFACE)
target_include_directories(vlm_common INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(vlm_common INTERFACE
    CUDA::cudart
    CUDA::cublas
    ${TENSORRT_LIB}
    ${TENSORRT_ONNX_LIB}
)

# 占位检查：当 src/tools/verify_vit_trt.cpp 写好后自动启用目标
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/tools/verify_vit_trt.cpp")
    add_executable(verify_vit_trt
        src/vision/trt_vit_runner.cpp
        src/tools/verify_vit_trt.cpp
    )
    target_link_libraries(verify_vit_trt PRIVATE vlm_common)
endif()

add_executable(verify_weight_loader
    src/core/weight_loader.cpp
    src/tools/verify_weight_loader.cpp
)
target_include_directories(verify_weight_loader PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_weight_loader PRIVATE
    CUDA::cudart
)

add_executable(verify_basic_kernels
    src/kernels/elementwise_kernels.cu
    src/tools/verify_basic_kernels.cpp
)
target_include_directories(verify_basic_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_basic_kernels PRIVATE
    CUDA::cudart
)

add_executable(verify_w4a16_gemv
    src/core/weight_loader.cpp
    src/kernels/w4a16_gemv.cu
    src/tools/verify_w4a16_gemv.cpp
)
target_include_directories(verify_w4a16_gemv PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_w4a16_gemv PRIVATE
    CUDA::cudart
)

add_executable(verify_attention
    src/kernels/attention_kernels.cu
    src/tools/verify_attention.cpp
)
target_include_directories(verify_attention PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_attention PRIVATE
    CUDA::cudart
)

add_executable(verify_lm_head
    src/core/weight_loader.cpp
    src/kernels/lm_head_kernels.cu
    src/tools/verify_lm_head.cpp
)
target_include_directories(verify_lm_head PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_lm_head PRIVATE
    CUDA::cudart
)

add_executable(verify_llm_decode
    src/core/weight_loader.cpp
    src/kernels/elementwise_kernels.cu
    src/kernels/w4a16_gemv.cu
    src/kernels/attention_kernels.cu
    src/kernels/lm_head_kernels.cu
    src/llm/qwen25_vl_llm_runner.cpp
    src/tools/verify_llm_decode.cpp
)
target_include_directories(verify_llm_decode PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(verify_llm_decode PRIVATE
    CUDA::cudart
    CUDA::cublas
)

add_executable(vlm_infer
    src/core/weight_loader.cpp
    src/vision/trt_vit_runner.cpp
    src/kernels/elementwise_kernels.cu
    src/kernels/w4a16_gemv.cu
    src/kernels/attention_kernels.cu
    src/kernels/lm_head_kernels.cu
    src/llm/qwen25_vl_llm_runner.cpp
    src/tools/vlm_infer.cpp
)
target_link_libraries(vlm_infer PRIVATE vlm_common)