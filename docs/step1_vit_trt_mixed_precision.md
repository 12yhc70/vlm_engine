# Step 1：TensorRT 10 视觉前端（ViT）混合精度调优复盘

## 1. 目标与背景
将 `Qwen2.5-VL-3B-Instruct` 的 32 层视觉编码器（`448×448` 静态输入 `[1024, 1176]` → 合并后输出 `[256, 2048]`）导出为 ONNX 并构建 TensorRT 10.13 引擎，在 RTX 4060 (SM 8.9) 上以 C++17 零拷贝接口（`setTensorAddress + enqueueV3`）运行，要求对齐 PyTorch FP16 Golden 满足 `CosSim >= 0.999`。

---

## 2. 三种构建方案实测对比（RTX 4060, 50 iters）

| Engine | 构建方式 | CosSim | MAE | Mean 延迟 | FPS | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `vit_448_fp16.engine` | 纯 `--fp16` | `0.135347` | `0.755951` | `35.401 ms` | `28.25` | `[FAIL]`（严重溢出） |
| `vit_448_bf16.engine` | 纯 `--bf16` | `0.998517` | `0.033571` | `54.072 ms` | `18.49` | `[FAIL]`（略低于 0.999 且慢） |
| **`vit_448_fp16_safe.engine`** | **FP16 主干 + 488 层 RMSNorm/Softmax FP32** | **`0.999260`** | **`0.017506`** | **`34.681 ms`** | **`28.83`** | **`[PASS]`（比 BF16 快 1.56×）** |

---

## 3. 核心底层原理与踩坑复盘

### 坑 1：为什么纯 FP16 会精度雪崩（`CosSim = 0.135`）？
- FP16 只有 5 位指数，最大可表示正数仅 **`65504`**。
- 32 层 ViT 经多层残差累加后存在激活离群点（Outliers，如 $|x| \approx 300$）。`RMSNorm` 计算 $\text{mean}(x^2)$ 时，$300^2 = 90000 > 65504$，直接溢出为 `Inf`（或被截断），后续 `rsqrt` 失效并沿残差网络逐层放大。
- *对比*：PyTorch FP16 Golden 没崩是因为 `transformers` 的 `Qwen2RMSNorm.forward()` 源码显式将 `hidden_states` 转为 `fp32` 计算平方均值后再转回 `fp16`。

### 坑 2：为什么纯 BF16 救回了溢出但反而慢 54% 且精度略低？
- BF16 有 8 位指数（范围同 FP32 达 $3.4\times 10^{38}$），消除了溢出；但仅有 **7 位尾数**（FP16 为 10 位），32 层舍入误差累积导致 `CosSim = 0.998517`。
- RTX 4060（Ada Lovelace 消费卡）上，FP16 Tensor Core 支持 FP16 累加（峰值吞吐为 BF16 的 2×），且 TensorRT 对 FP16 的 MHA/GEMM 融合内核最成熟，纯 BF16 容易回退并产生额外 `BF16 ↔ FP32` 重排。

### 坑 3：`trtexec --layerPrecisions="*:fp16,*Pow*:fp32"` 为何无效？
- `trtexec` 的 `--layerPrecisions` **不支持 `*Pow*` 通配符**（仅支持单独的 `*` 表示全部层），导致 `*:fp16` 反而把所有 `/norm*/Pow` 和 `/norm*/ReduceMean` 强制压回 FP16。
- **解法**：编写 [03_build_vit_trt.py](../python/03_build_vit_trt.py)，用 TensorRT Python API 遍历全部 6634 层，配合 `BuilderFlag.OBEY_PRECISION_CONSTRAINTS` 精准将 488 层 `/norm*`、`/merger/ln_q/*`、`Softmax`、`Reduce` 锁定为 FP32，其余 GEMM 保持高速 FP16。因 `RMSNorm/Softmax` 为 Memory-bound 且转换在寄存器内融合，几乎零额外耗时（`34.68 ms`）。

---

## 4. 面试高频 Q&A
1. **TensorRT C++ 资源析构有什么坑？**
   - 必须严格按逆序析构：`IExecutionContext → ICudaEngine → IRuntime → ILogger`（C++ 类成员按声明逆序析构，因此在 `TrtVitRunner` 中按 `logger_ → runtime_ → engine_ → context_` 顺序声明）。
2. **混合精度部署的黄金法则是什么？**
   - **计算密集型（GEMM/Conv/Attention）走低精度（FP16/INT4）吃满算力与带宽，数值敏感的规约算子（RMSNorm/LayerNorm/Softmax/Reduce）守 FP32 精度底线。**
