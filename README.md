# vlm_engine — Qwen2.5-VL-3B 纯 C++17 + CUDA + TensorRT 10 端侧多模态推理引擎

一个从零手写的端侧多模态视觉语言模型（VLM）推理引擎，基于 **C++17 + CUDA 12.9 + TensorRT 10 + cuBLAS** 实现 **Qwen2.5-VL-3B-Instruct** 的完整推理链路（推理核心零 PyTorch / ONNX Runtime / 第三方推理框架依赖）。

在单张 **NVIDIA RTX 4060 Laptop (8 GiB)** 上实测：
- **总显存占用**：**`4.44 / 8.00 GiB`**（较原生 PyTorch FP16 降低 **44.5%**，彻底消除 8 GB 显存换页）
- **端到端 TTFT（ViT + 271 Token Prefill）**：**`141 ~ 144 ms`**（较原生 PyTorch FP16 提速 **`15.6×`**）
- **Decode 生成速度**：多模态长上下文 **`70 ~ 75 tokens/s`**（较 PyTorch FP16 提速 **`4.6×`**），短上下文纯文本 **`94.2 tokens/s`**

---

## 系统架构

```text
  448x448 Image Patches [1024, 1176] (FP32)             User Prompt Token IDs
                      │                                           │
                      ▼                                           ▼
     ┌──────────────────────────────────┐          ┌─────────────────────────────┐
     │   TrtVitRunner (TensorRT 10.13)  │          │  Embedding Lookup (CUDA)    │
     │  FP16 + 488 层 RMSNorm/Softmax   │          │  embed_tokens [151936,2048] │
     │       精确锁 FP32 (~31 ms)        │          └─────────────┬───────────────┘
     └────────────────┬─────────────────┘                        │
                      │ GPU 零拷贝 FP32 → FP16                    │
                      └───────────────┬──────────────────────────┘
                                      ▼
           ┌────────────────────────────────────────────────────────┐
           │    Qwen25VLLlmRunner (36 Layers, Pure C++17 + CUDA)    │
           │                                                        │
           │  [Prefill 路径 — Compute-Bound]                        │
           │    W4→FP16 反量化 + cuBLAS Tensor Core GEMM (FP32累加) │
           │    + 3D M-RoPE [16,24,24] + Causal Online Softmax GQA  │
           │    (271 tokens 仅 110 ms，较逐 token GEMV 提速 22.1×)   │
           │                                                        │
           │  [Decode 路径 — Memory-Bound + CUDA Graph]             │
           │    GPU 间接指针 d_step_meta_[5] + 单次捕获 ~435 Kernels │
           │    FusedAddRMSNorm → W4A16 GEMV V1.5 (286.7 GB/s) →    │
           │    3D M-RoPE → KV Append → Online Softmax GQA → SwiGLU │
           │    → FP16 lm_head (238.4 GB/s) → GPU Argmax            │
           └────────────────────────────────────────────────────────┘
```

---

## 核心技术亮点

1. **TensorRT 10 视觉前端混合精度调优**
   - 定位纯 FP16 下 ViT 深层 `RMSNorm` 平方和超过 `65504` 导致的精度雪崩（`CosSim = 0.135`），以及 `trtexec --layerPrecisions` 不支持通配符的局限；
   - 通过 TensorRT Python API 遍历网络层精确锁定 488 层 `RMSNorm / Softmax / Reduce` 为 FP32，将 `CosSim` 提升至 **`0.999260`**，延迟稳定 **`34.68 ms`**（较纯 BF16 提速 **`1.56×`**）。
2. **自定义 256 字节对齐量化格式 (`VLMW4A16`) 与零碎片加载器**
   - Group=128 对称 INT4（`+8` 无符号偏移，免除 `qzeros` 访存开销），将 7.5 GB 模型 LLM 权重压缩至 **`1.912 GiB`**（686 个张量全部 256B 对齐）；
   - 单次 `cudaMalloc` 整块显存池 + 64 MB Pinned Memory 流式上传（主机内存峰值仅 64 MB，加载耗时 `1.35 s`）；推理期全程复用固定 Scratchpad，零动态显存分配。
3. **手写全套高性能 CUDA 算子与硬件级调优**
   - **W4A16 GEMV 三代演进**：发现盲目全 `uint4` 向量化（V2）因寄存器暴涨压低 SM Occupancy 与 `x` 64 字节跨步访存导致带宽腰斩（`100 GB/s`）；设计 **V1.5**（保留 `uint32` 权重保高 Occupancy + `uint4` 读 `x` + 位移去整除 + 乘法分配律外提 `scale`），将有效带宽提升至 **`286.7 GB/s`（2.8×）**；
   - **FP16 `lm_head` (`[151936 × 2048]`, 622 MB)**：完全绕过 L2 Cache，实测真实物理 GDDR6 带宽 **`238.4 GB/s`**（RTX 4060 理论峰值 256 GB/s 的 **93.1%**）；
   - **Online Softmax GQA Attention**：单遍扫描、零 Shared Memory、支持任意长上下文，与 CPU FP64 两遍 Safe Softmax 对齐至 `CosSim = 1.000000`（`MaxErr = 1.5e-5`）；
   - **Qwen2.5-VL 3D M-RoPE**：严格实现 `mrope_section = [16, 24, 24]` 空间坐标旋转与 `pos_base + max(1, H, W)` 坐标衔接。
4. **系统级深度优化（Batched Prefill + CUDA Graph）**
   - **Batched Prefill**：共享 43 MB 反量化缓冲 + `cuBLAS` FP16 Tensor Core GEMM，每层权重仅读 1 遍，将 271 token Prefill 从 `2509 ms` 降至 **`110 ms`（22.1×）**；
   - **CUDA Graph Decode**：引入 GPU 侧间接步进元信息 `d_step_meta_[5]`，捕获 36 层 ~435 个 Kernel 为单次 `cudaGraphLaunch`，消除 Windows WDDM 发射开销；
   - **并发排障**：定位并修复 `cudaStreamNonBlocking` 与默认 Stream 0 之间的 H2D 跨流数据竞争。

---

## 实测性能基准（RTX 4060 Laptop 8 GiB）

> 完整分模块精度与性能数据见 [docs/benchmark_report.md](docs/benchmark_report.md)。

| 指标（同一 448×448 测试图 + 271 Tokens） | 原生 PyTorch FP16 | `vlm_engine`（初版） | **`vlm_engine`（优化版）** | vs PyTorch 提升 |
| :--- | :---: | :---: | :---: | :---: |
| **总显存占用（含系统）** | `8.00 / 8.00 GiB` | `4.35 / 8.00 GiB` | **`4.44 / 8.00 GiB`** | **-44.5%** |
| **模型冷启动加载** | `9.21 s` | `~1.5 s` | **`~1.5 s`** | **~6×** |
| **端到端 TTFT（ViT + Prefill）** | `2255.40 ms` | `2556.29 ms` | **`144.20 ms`** | **`15.6×`** |
| **LLM Decode 速度** | `16.23 tokens/s` | `71.39 tokens/s` | **`75.01 tokens/s`** | **`4.6×`** |

---

## 目录结构

```text
vlm_engine/
├── CMakeLists.txt
├── docs/
│   └── benchmark_report.md                  # 完整性能与调优报告
├── include/vlm/
│   ├── core/
│   │   ├── cuda_utils.hpp                   # RAII CudaStream / CudaEvent / DeviceBuffer
│   │   ├── weight_format.hpp                # 256B 对齐 VLMW4A16 二进制协议定义
│   │   └── weight_loader.hpp                # 单池显存 + 64MB Pinned 流式加载器
│   ├── kernels/
│   │   ├── elementwise_kernels.cuh          # RMSNorm / FusedAddRMSNorm / SwiGLU / 3D M-RoPE / FP32→FP16
│   │   ├── w4a16_gemv.cuh                   # W4A16 GEMV V1.5 / W4 反量化 / BiasAdd
│   │   ├── attention_kernels.cuh            # KV Append / Online Softmax GQA (Decode/Prefill/Graph 间接版)
│   │   └── lm_head_kernels.cuh              # Embedding Lookup / FP16 lm_head GEMV / GPU Argmax
│   ├── vision/trt_vit_runner.hpp            # TensorRT 10.13 零拷贝 ViT 推理器
│   └── llm/qwen25_vl_llm_runner.hpp         # 36 层 LLM 引擎（Batched Prefill + CUDA Graph Decode）
├── src/
│   ├── core/weight_loader.cpp
│   ├── kernels/                             # 全部手写 CUDA Kernel 实现 (.cu)
│   ├── vision/trt_vit_runner.cpp
│   ├── llm/qwen25_vl_llm_runner.cpp
│   └── tools/                               # 端到端推理与各阶段独立精度/性能验收工具
└── python/
    ├── 01_dump_golden.py                    # 导出 PyTorch FP16 黄金对齐数据
    ├── 02_export_vit_onnx.py                # 导出 Qwen2.5-VL ViT ONNX (448x448)
    ├── 03_build_vit_trt.py                  # 构建 FP16 + 488 层 FP32 RMSNorm TensorRT 引擎
    ├── 04_pack_llm_w4a16.py                 # 打包 LLM 权重为 256B 对齐 Group=128 INT4
    ├── 05_benchmark_vs_pytorch.py           # 同硬件 PyTorch FP16 横向对比脚本
    └── 06_run_image_demo.py                 # 任意本地图片 + 中英文自定义提问交互脚本
```

---

## 快速构建与运行（Windows + CUDA 12.9 + TensorRT 10.13）

### 1. 编译全部目标
```powershell
cmd /c "call D:\VS\Common7\Tools\VsDevCmd.bat -arch=x64 -host_arch=x64 -vcvars_ver=14.44 && cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -B D:\vlm_engine\build -S D:\vlm_engine && cmake --build D:\vlm_engine\build"
```

### 2. 运行端到端多模态推理（任意图片 + 中文/英文提问）
```powershell
D:\Anaconda3\envs\deep-learning\python.exe D:\vlm_engine\python\06_run_image_demo.py `
    --image "path\to\your_image.jpg" `
    --prompt "请用中文详细描述这张图片的内容。" `
    --max-tokens 512
```

### 3. 运行各模块独立精度与带宽验收
```powershell
$env:PATH = "D:\TRT\TensorRT-10.13.3.9\lib;D:\TRT\CUDA\bin;$env:PATH"

D:\vlm_engine\build\verify_vit_trt.exe D:\vlm_engine\artifacts\vit_448_fp16_safe.engine
D:\vlm_engine\build\verify_weight_loader.exe
D:\vlm_engine\build\verify_basic_kernels.exe
D:\vlm_engine\build\verify_w4a16_gemv.exe
D:\vlm_engine\build\verify_attention.exe
D:\vlm_engine\build\verify_lm_head.exe
D:\vlm_engine\build\verify_llm_decode.exe
D:\vlm_engine\build\vlm_infer.exe
```
