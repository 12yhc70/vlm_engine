# Step 3：Embedding、`lm_head` 与 36 层 LLM 推理器串联复盘

## 1. Step 3.1：词表查表、`FP16 lm_head` 与 GPU Argmax
- **权重复用（`tie_word_embeddings = true`）**：`Qwen2.5-VL-3B` 的输入词表和输出分类头共享 `model.embed_tokens.weight`（`[151936, 2048]` FP16，约 `622 MB`），直接省掉一份 622 MB 显存。
- **`fp16_gemv_to_fp32_kernel`**：1 个 Warp 算 1 行，`uint4`（每次 8 个 `half` = 4 个 `half2`）合并读取权重和激活，输出 FP32 `logits[151936]`。
- **`argmax_fp32_kernel`**：单 Block 256 线程在 GPU 端两级规约找出最大下标，每次 Decode **只需拷 4 字节 `token_id` 回 CPU**（而非 600 KB 的 `logits`）。

### 实测结果（RTX 4060）
- `Embedding Lookup`：4 个真实 token 比特级完全一致 `[PASS]`
- **`FP16 lm_head GEMV [151936 × 2048]`**：`CosSim = 1.000000`，`MaxErr = 0.000000`，耗时 **`2.613 ms`**
  - 由于 `622 MB >> 32 MB L2 Cache`，本次测得的是 RTX 4060 真实物理 GDDR6 带宽：**`238.442 GB/s`（理论峰值 256 GB/s 的 93.1%！）**
- `GPU Argmax`：与 CPU `std::max_element` 结果 100% 一致 `[PASS]`

---

## 2. Step 3.2：36 层 `Qwen25VLLlmRunner` 架构设计

### 关键工程优化
1. **初始化期一次性绑定全部 36 层权重指针**：推理热路径零 `std::unordered_map` 哈希查找。
2. **全程固定 Scratchpad 显存池**：所有中间激活张量（`d_hidden_`, `d_norm_`, `d_q/k/v_`, `d_gate/up_`, `d_logits_`）与 36 层连续 KV Cache 在构造函数中一次性分配，推理期**零动态 `cudaMalloc`/`cudaFree`**。
3. **全程零独立 `residual_add` Kernel（工业级融合链路）**：
   - 第 0 层入口：独立 `RMSNorm`；
   - 每层 Attention 后：`FusedAddRMSNorm(d_hidden_, d_proj_out_, post_attn_norm, d_norm_)`；
   - 每层 MLP 后：将残差相加 2 **融合进下一层的 `input_layernorm`**（第 35 层末尾则融合进 `final_norm`）。
4. **双入口接口设计**：同时暴露 `forward_token(...)`（文本 token）与 `forward_embed(...)`（直接接收 GPU 上的 `[2048]` 视觉特征），为 Step 4 多模态零拷贝合体做好铺垫。

---

## 3. 端到端纯文本首次验收（RTX 4060）
- **输入 Prompt**：`"<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"`（15 tokens）
- **生成输出**：`'The capital of France is Paris.<|im_end|>'`（首跑即 100% 精准回答并在 EOS `151645` 处自动停止）
- **实测速度**：
  - Decode 吞吐：**`94.23 tokens/s`**（`10.61 ms/token`）
  - TTFT（15 tokens）：`124.80 ms`
