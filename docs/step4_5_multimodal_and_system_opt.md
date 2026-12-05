# Step 4 & Step 5：多模态合体与三大系统级深度优化复盘

## 1. Step 4：TensorRT ViT + 3D M-RoPE 视觉语言融合

### Qwen2.5-VL 3D M-RoPE 坐标编排规则（关键细节）
对一张 `448×448` 图像（经 `patch_size=14` 与 `spatial_merge=2` 后得到 `16×16 = 256` 个视觉 token）：
1. 前缀 4 个文本 token（`<|im_start|>user\n<|vision_start|>`）：坐标 `(T, H, W) = (0..3, 0..3, 0..3)`；
2. 中间 256 个视觉 token（第 `r` 行第 `c` 列，`r, c ∈ [0, 15]`）：
   - `T = 4`，`H = 4 + r`，`W = 4 + c`；
3. 后缀提问文本（`<|vision_end|>...`）：起始坐标从 **`4 + max(1, 16, 16) = 20`** 继续递增（**不是 `4 + 256 = 260`**！）；
4. 视觉特征衔接：`TrtVitRunner` 输出的 `[256, 2048]` FP32 特征通过 8 行 GPU Kernel `launch_fp32_to_fp16` **直接在显存内转 FP16 拼入 Prefill 输入矩阵**，全程零主机拷贝。

### 首次多模态点亮结果
- 输入 448×448 测试图，引擎精准输出：`'A green circle is located on the right side of the image.<|im_end|>'`（不仅识别颜色与形状，空间方位也 100% 准确，验证 3D M-RoPE 无误）。
- 暴露出的最大瓶颈：逐 token 循环调 271 次 GEMV 导致 Prefill 高达 **`2509.38 ms`**（重复从显存读 1.46 GB 权重 271 遍 ≈ 400 GB）。

---

## 2. Step 5 三大系统级深度优化

### P0：Batched Prefill（反量化 + `cuBLAS` FP16 Tensor Core GEMM + Causal GQA）
- **核心思路**：Prefill 阶段 `num_tokens = 271` 是 **Compute-Bound（计算密集型）**，绝不能用 Memory-Bound 的 GEMV 逐 token 跑。
- **实现**：
  1. 预分配 1 块共享反量化权重缓冲 `d_w_fp16_`（最大 `[11008, 2048]` FP16 ≈ `43 MB`，36 层全部复用）；
  2. 每层线性投影前调 `launch_dequant_w4_to_fp16` 将 W4 权重一次性解包到 `d_w_fp16_`（每层权重仅从显存读 **1 遍**）；
  3. 调用 `cublasGemmEx(CUBLAS_OP_T, CUBLAS_OP_N, N, T, K, ..., CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP)` 吃满 RTX 4060 Ada Tensor Core（FP32 累加保精度）；
  4. 配套 2D Grid 的 `gqa_prefill_attention_kernel` 完成全序列因果注意力。
- **实测收益**：271 token Prefill 从 **`2509.38 ms` 暴降至 `110 ~ 113 ms`（22.15× 提速！）**，端到端 TTFT 从 `2.56 s` 砍到 **`141 ~ 144 ms`**，输出比特级一致。

### P1：CUDA Graph Decode（GPU 侧间接步进元信息）
- **难点**：Decode 阶段每生成一个 token 需发射 ~435 个独立 Kernel（Windows WDDM 驱动发射开销显著），但直接用静态 CUDA Graph 会因 `cur_pos` 和 `seq_len` 每步 +1 而无法复用。
- **工业级解法**：
  1. 在显存固定位置开辟 20 字节的 `d_step_meta_[5] = {token_id, pos_t, pos_h, pos_w, cur_pos}`；
  2. 编写间接版 `kv_cache_append_indirect_kernel` 与 `gqa_decode_attention_indirect_kernel`，在 GPU 端直接读取 `*d_cur_pos`；
  3. 首次 Decode 用 `cudaStreamBeginCapture` 一次性捕获全网 ~435 个 Kernel 到 `cudaGraphExec_t`；后续每步仅 20B 异步更新 `d_step_meta_` + **单次 `cudaGraphLaunch`**！
- **实测收益**：零精度损失、仅 +0.01 GiB 显存，Decode 从 `71.39 tok/s` 提升至 **`75.01 tok/s`**（154 token 长生成场景从 `66.07` 提升至 **`69.51 tok/s`**，单 token 稳定节省 `~0.75 ms` 发射开销）。

### P2：同硬件 PyTorch FP16 横向对比（RTX 4060 8 GiB）
- 原生 PyTorch FP16 权重占 `7.10 GiB`，叠加桌面显存打满 `8.00 GiB` 触发 WDDM 共享内存换页 → `TTFT = 2255.40 ms`，`Decode = 16.23 tokens/s`；
- **`vlm_engine`** 总显存仅 **`4.44 GiB`（-44.5%）**，全量常驻 GDDR6 → **`TTFT = 144.20 ms`（15.6× 提速）**，**`Decode = 75.01 tokens/s`（4.6× 提速）**。
