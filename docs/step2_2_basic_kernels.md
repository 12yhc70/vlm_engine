1. 模块定位
补齐 Qwen2.5-VL Decoder 每一层除线性层和 Attention 之外的 4 个核心算子：RMSNorm、FusedAddRMSNorm、SwiGLU、3D M-RoPE（全部手写 CUDA，不依赖任何第三方框架）。
2. 关键硬件优化手法（对应代码亮点）
FP32 内部计算 + FP16 显存 I/O：sum_sq 平方和、rsqrtf、expf、sincosf 全在 FP32 寄存器内完成，规避 FP16 溢出（65504）和尾数舍入失真。
uint4（128-bit）向量化读写：hidden=2048、inter=11008 均为 8 的倍数，单条 LDG.E.128 吞下 8 个 FP16，访存指令数降至 1/8。
两级规约（Warp Shuffle + 极小 Shared Memory）：RMSNorm 1 个 Block 管 1 个 Token（256 线程 × 8 元素 = 2048），Warp 内用 __shfl_down_sync 寄存器直连 5 步折叠，Warp 间仅用 32 个 float 的 Shared Memory 汇总。
算子融合（Kernel Fusion）：
FusedAddRMSNorm 把残差加和归一化合二为一，减少一次整行全局显存读写；
M-RoPE 把 Q（16 头）和 K（2 头）合在同一个 Kernel里一次旋完，减少 Decode 阶段 Kernel Launch 开销，并原生支持 Qwen2.5-VL 的 mrope_section = [16, 24, 24] 3D 位置编码。
3. 实测精度与性能数据
算子	            CosSim（vs CPU FP64）	MaxAbsErr	     单次耗时	       有效带宽（L2 命中）
RMSNorm	                1.000000	        0.000977	    0.008 ms	        247.8 GB/s
FusedAddRMSNorm	        1.000000	        0.001878	    0.008 ms	        527.7 GB/s
SwiGLU	                1.000000	        0.000977	    0.016 ms	        1068.4GB/s
M-RoPE (Q / K)	        1.000000	        0.000977	    0.013 ms	        179.0 GB/s
4. 面试Q&A
为什么 SwiGLU 测出了 1068 GB/s，超过 RTX 4060 的 256 GB/s 显存带宽？（总数据量 16.9 MB < Ada 24/32 MB L2 Cache，200 次循环命中 L2；面试时主动点出这个细节非常加分。）
Decode 阶段 num_tokens = 1 跑 RMSNorm 时，GPU 的 SM 利用率是多少？（1 个 Block 只能进 1 个 SM，利用率 1/24 ≈ 4.2%，但单 token 仅 4 KB 数据耗时 ~4 μs，主要瓶颈在 GEMV。）
Qwen2.5-VL 的 3D M-RoPE 和普通 1D RoPE 区别是什么？（把 head_dim/2 = 64 对频率按 [16, 24, 24] 切三段分别绑定 (T, H, W) 坐标；纯文本 token 时 T==H==W 自动退化为 1D RoPE。）
