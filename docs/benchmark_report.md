# Qwen2.5-VL-3B C++17 + CUDA + TensorRT 10 端侧多模态推理引擎性能报告

> **硬件环境**：NVIDIA GeForce RTX 4060 Laptop GPU（Ada Lovelace SM 8.9，24 SM，3072 CUDA Cores，8 GiB GDDR6，理论显存带宽 256 GB/s）  
> **软件栈**：Windows 11 / MSVC 14.44 (C++17) / CUDA 12.9.86 / TensorRT 10.13.3.9 / cuBLAS 12.9（零 PyTorch/ONNXRuntime/第三方推理框架依赖）

---

## 1. 端到端横向对比（同硬件 RTX 4060，同一 448×448 测试图 + 271 Tokens 输入）

| 指标 | 原生 PyTorch FP16 (`transformers`) | 自研 `vlm_engine`（Step 4 初始版） | **自研 `vlm_engine`（Step 5 深度优化版）** | vs PyTorch FP16 提升 |
| :--- | :---: | :---: | :---: | :---: |
| **总显存占用（含系统）** | `8.00 / 8.00 GiB`（触发共享内存换页） | `4.35 / 8.00 GiB` | **`4.44 / 8.00 GiB`** | **-44.5% 显存** |
| **模型加载耗时** | `9.21 s` | `~1.5 s` | **`~1.5 s`** | **~6× 冷启动加速** |
| **ViT 视觉编码延迟** | 含于 TTFT | `46.91 ms`（冷） | **`30.91 ms`（热态 32.3 FPS）** | TensorRT 10 混合精度 |
| **LLM Prefill (271 tok)** | 含于 TTFT | `2509.38 ms`（逐 token GEMV） | **`113.28 ms`（Batched Tensor Core GEMM）** | **Prefill 22.15× 提速** |
| **端到端 TTFT（首字延迟）** | `2255.40 ms` | `2556.29 ms` | **`144.20 ms`** | **`15.64×` 提速** |
| **LLM Decode 速度** | `16.23 tokens/s` (`61.60 ms/tok`) | `71.39 tokens/s` (`14.01 ms/tok`) | **`75.01 tokens/s` (`13.33 ms/tok`, CUDA Graph)** | **`4.62×` 提速** |
| **输出文本** | `"The image is a simple graphic design featuring a green circle on a dark blue background."` | `"A green circle is located on the right side of the image."` | **`"A green circle is located on the right side of the image."`** | 语义与空间方位 100% 准确 |

> **关键分析**：在 8 GB 显存的 RTX 4060 上，原生 PyTorch FP16 仅模型权重就占 `7.10 GiB`，叠加桌面显存后直接打满 `8.00 GiB` 并触发 WDDM 共享内存（PCIe 系统内存）换页，导致 TTFT 高达 2.25 秒、Decode 跌至 16.2 tok/s；而 `vlm_engine` 通过 W4A16 量化（`1.912 GiB`）+ TensorRT 视觉引擎（`1.28 GB`）+ 固定显存池，将总显存压至 `4.44 GiB`（全量常驻 GDDR6），实现 **15.6× TTFT 加速**与 **4.6× Decode 加速**。

---

## 2. 核心子模块与调优实测数据

### 2.1 TensorRT 10 视觉前端混合精度调优（`448×448` ViT，32 层）

| Engine | 构建策略 | CosSim（vs PyTorch FP16） | Mean 延迟 | FPS | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `vit_448_fp16.engine` | 纯 `--fp16` | `0.135347` | `35.401 ms` | `28.25` | `[FAIL]`（RMSNorm 平方超 `65504` 溢出） |
| `vit_448_bf16.engine` | 纯 `--bf16` | `0.998517` | `54.072 ms` | `18.49` | `[FAIL]`（7-bit 尾数累积误差 + 消费卡 BF16 较慢） |
| **`vit_448_fp16_safe.engine`** | **FP16 主干 + 488 层 RMSNorm/Softmax FP32** | **`0.999260`** | **`34.681 ms`** | **`28.83`** | **`[PASS]`（比 BF16 快 1.56×）** |

### 2.2 W4A16 GEMV 三代调优对比（真实 Qwen2.5-VL 权重，vs CPU FP64）

| 版本 | 核心实现 | `q_proj [2048×2048]` | `gate_proj [11008×2048]` | `down_proj [2048×11008]` | CosSim |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **V1** | 1 Warp/行 + `uint32` 读权重 + 逐 `half` 读 `x` | `0.021 ms` (`102.7 GB/s`) | `0.061 ms` (`192.3 GB/s`) | `0.062 ms` (`186.9 GB/s`) | `1.000000` |
| **V2** | 权重+激活全改 `uint4`（反优化案例） | `0.026 ms` (`84.3 GB/s`) | `0.116 ms` (`100.7 GB/s`) | `0.114 ms` (`102.4 GB/s`) | `1.000000` |
| **V1.5** | **保高 Occupancy (`uint32` 权重) + `uint4` 读 `x` + 位移去整除 + 外提 `scale`** | **`0.011 ms` (`193.7 GB/s`)** | **`0.043 ms` (`273.3 GB/s`)** | **`0.041 ms` (`286.7 GB/s`)** | **`1.000000`** |

- **622 MB 词表 `FP16 lm_head [151936×2048]`**（完全绕过 L2 Cache）：`2.613 ms`，实测真实物理 GDDR6 带宽 **`238.442 GB/s`（93.1% 理论峰值）**，`MaxErr = 0.000000`。

### 2.3 基础算子与 Online Softmax GQA Attention

| 算子 | 规模 | CosSim（vs CPU FP64） | MaxAbsErr | 单次耗时 |
| :--- | :--- | :---: | :---: | :---: |
| `RMSNorm` / `FusedAddRMSNorm` | `T=256, H=2048` | `1.000000` | `0.000977` | `0.008 ms` |
| `SwiGLU` | `T=256, Inter=11008` | `1.000000` | `0.000977` | `0.016 ms` |
| `3D M-RoPE (Q+K)` | `T=256, 16Q/2KV, [16,24,24]` | `1.000000` | `0.000977` | `0.013 ms` |
| `Online Softmax GQA Decode` | `seq_len = 64 / 512 / 2048` | `1.000000` | `0.000015` | `0.019 / 0.156 / 0.546 ms` |

### 2.4 系统级深度优化（Step 5）
1. **Batched Prefill（反量化 + `cuBLAS` FP16 Tensor Core GEMM + Causal GQA）**：
   - 将 271 token Prefill 从逐 token 重复读权重 271 遍（~400 GB）优化为每层权重仅读 1 遍 + Tensor Core GEMM，Prefill 延迟从 **`2509.38 ms` 降至 `113.28 ms`（22.15× 提速）**。
2. **CUDA Graph Decode（GPU 间接步进元信息 `d_step_meta_[5]`）**：
   - 解决 Decode 阶段 `cur_pos` 每步递增无法直接复用静态图的痛点：将 `{token_id, pos_t, pos_h, pos_w, cur_pos}` 放进 GPU 显存，由间接版 KV Append 与 GQA Attention Kernel 在设备端读取，一次性捕获 36 层 ~435 个 Kernel 到单个 `cudaGraphExec_t`，将 Decode 从 `71.39 tok/s` 提升至 **`75.01 tok/s`**（单 token 消除 `0.68 ms` CPU/WDDM 发射开销）。
3. **纯文本 Decode（短上下文 `seq_len=15`）**：达到 **`94.23 tokens/s` (`10.61 ms/token`)**。
