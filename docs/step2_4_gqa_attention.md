# Step 2.4：KV Cache 与 GQA Decode Attention（Online Softmax）复盘

## 1. 模块目标与 Qwen2.5-VL-3B 注意力结构
- **GQA（Grouped Query Attention）参数**：`num_q_heads = 16`，`num_kv_heads = 2`，`head_dim = 128`，分组比 `gqa_ratio = 16 / 2 = 8`（`Q head 0..7` 共享 `KV head 0`，`Q head 8..15` 共享 `KV head 1`）。
- **KV Cache 显存排布**：每层采用 `[num_kv_heads, max_seq_len, head_dim]`（FP16）。
  - 这样在 Decode 阶段按 `kv_head = q_head / 8` 顺序扫描历史位置 `t = 0 .. seq_len - 1` 时，`k_cache[kv_head, t, 0..127]` 地址完全连续；
  - 显存极省：36 层 × `max_seq_len = 2048` 总计仅占 `36 × 2 × 2 × 2048 × 128 × 2 B = 72 MB`。

---

## 2. 核心算法：Online Softmax（FlashAttention 核心原理）
传统 Safe Softmax 需要扫两遍历史序列并开辟 `score[seq_len]` 临时数组；**Online Softmax** 仅维护两个 FP32 标量（当前最大值 `m`、当前指数分母和 `l`），**单遍扫描、零 Shared Memory、支持任意长上下文**：

每遍历一个历史位置 `t`（算出缩放点积 `score`）：
```cuda
const float m_new = fmaxf(m, score);      // 1. 更新历史最大值
const float alpha = expf(m - m_new);      // 2. 旧累加结果的修正系数（<= 1.0）
const float p     = expf(score - m_new);  // 3. 当前 token 的未归一化权重（<= 1.0）
l = l * alpha + p;                        // 4. 更新指数分母和
o_reg[i] = o_reg[i] * alpha + p * v_val;  // 5. 旧输出按 alpha 缩放并累加新 V
m = m_new;
```
扫描结束后循环外只算 1 次 `inv_l = 1.0f / l`，写回 `out[d] = __float2half(o_reg[i] * inv_l)`。

---

## 3. 线程映射与 Warp 协作
- **Grid / Block**：`gridDim.x = 16`（1 个 Block 负责 1 个 Q Head），`blockDim.x = 32`（1 个 Warp）。
- **寄存器常驻**：`head_dim = 128`，每个线程负责 `4` 个维度（`lane + i * 32, i = 0..3`），进 Kernel 时把 `q_reg[4]` 一次性读入寄存器，全过程不再重复读 `Q`。
- **Warp 汇总 + 广播黄金搭档**：
  1. `__shfl_down_sync(0xFFFFFFFFu, dot, offset)` 将 32 线程局部点积 5 步折到 `lane 0`；
  2. `__shfl_sync(0xFFFFFFFFu, score, 0)` 将 `lane 0` 的完整 `score` 一条指令广播回全 Warp 32 线程，供全员同步更新 `o_reg[4]`。

---

## 4. 实测验收结果（RTX 4060，vs CPU FP64 两遍 Safe Softmax）

| 上下文长度 `seq_len` | CosSim | MaxAbsErr | 单层耗时 | 结论 |
| :---: | :---: | :---: | :---: | :---: |
| `64` | **`1.000000`** | `0.000118` | `0.019 ms` | `[PASS]` |
| `512` | **`1.000000`** | `0.000030` | `0.156 ms` | `[PASS]` |
| `2048` | **`1.000000`** | `0.000015` | `0.546 ms` | `[PASS]` |

---

## 5. 面试高频 Q&A
1. **为什么 `seq_len = 2048` 时耗时涨到 `0.546 ms`，工业界怎么进一步加速？**
   - 当前 `gridDim.x = 16`，而 RTX 4060 有 24 个 SM，导致 8 个 SM 闲置，且每个 Q 头由单个 Warp 串行扫完 2048 步；
   - 工业界采用 **FlashDecoding（Split-K）**：把 `seq_len` 沿序列维切成 `S` 段，启动 `16 × S` 个 Block 打满全部 SM 并行算局部 `(o_s, m_s, l_s)`，最后用一个极小规约 Kernel 按 Online Softmax 规则合并各段结果。
2. **Prefill 阶段怎么复用这套 Attention？**
   - 只需把 Grid 扩成 2D `dim3(num_q_heads, num_tokens)`，每个 Block `(q_head, tok)` 仅扫描因果历史 `t ∈ [0, start_pos + tok]`，在 `T=271` 时启动 `16 × 271 = 4336` 个 Block 100% 打满 24 个 SM。
