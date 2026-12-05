1、为什么SwiGLU带宽高达1068GB/s
RTX 4060 Laptop 的 GDDR6 理论显存带宽只有 ~256 GB/s。
测试数据量：gate + up + out 三个张量 = 3 × 256 × 11008 × 2 B ≈ 16.9 MB。
RTX 4060 有一块 24 MB / 32 MB 的超大 L2 Cache。
Benchmark 循环跑了 200 次同一块 16.9 MB 内存，第 1 次之后全部命中 L2 Cache（L2 带宽超过 1 TB/s）
测真实显存带宽，必须要么把张量开到 > 64 MB，要么每次迭代前 Flush L2 Cache，否则测出来的是“L2 虚高带宽”。
2. 为什么强转 uint4（128-bit 向量化访存）？
在 RMSNorm 和 SwiGLU 里我们都写了 reinterpret_cast<const uint4*>(x)：
如果按 half（2 字节）读：一个 Warp（32 线程）发一条指令只搬 64 B，处理 2048 个元素需要发大量访存指令，容易卡在指令发射（Instruction Issue）。
强转成 uint4（16 字节 = 8 个 half）：编译器会生成单条 LDG.E.128 指令，一个 Warp 一条指令搬走 32 × 16 B = 512 B（刚好 4 条 128B 缓存行），访存指令数砍到 1/8！
前提条件：首地址必须是 16 字节对齐的——这就是为什么 Step 1.4 我们特意把权重文件做成 256 字节对齐。
3. RMSNorm 里的两级规约（为什么用 __shfl_down_sync？）
RMSNorm 的难点在于：必须先算完整行 2048 个元素的平方和，才能得到 inv_rms，再回头缩放每个元素。
Grid/Block 映射：不同 Token 之间完全独立，所以 1 个 Block 负责 1 行（gridDim.x = num_tokens）；每个 Block 开 256 线程（8 个 Warp），2048 / 256 = 8，正好每个线程用 uint4 读一次就把整行吞进寄存器！
第一级规约（Warp 内 32 线程）：
for (int offset = 16; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
__shfl_down_sync 是 NVIDIA GPU 的寄存器直连指令——同 Warp 内相邻线程直接把寄存器里的 val 传给左边线程相加，不经过 Shared Memory、不需要 __syncthreads()，5 步（16→8→4→2→1）就聚到 lane 0。
第二级规约（8 个 Warp 之间）：8 个 Warp 的 lane 0 各自把结果写进 smem[0..7]，一次 __syncthreads() 后由 Warp 0 再做一次 warp_reduce_sum，得到全行总和。
为什么还要写 FusedAddRMSNorm？ 把残差相加 residual += x 和 RMSNorm 融在一个 Kernel 里，省掉了一次把 residual + x 写回显存再读出来的全局内存往返（这在 LLM Decode 阶段收益很大）。
4. Qwen2.5-VL 的 3D M-RoPE 到底干了什么？
普通 LLM 的 1D RoPE 每个 token 只有一个位置标量 pos；而视觉 token 有三维坐标 (T, H, W)。
head_dim = 128，按 NeoX 风格把 [0..63] 和 [64..127] 配成 64 对做二维旋转：
Qwen2.5-VL 用 mrope_section = [16, 24, 24]（总和 64）把 64 对频率切三段：
xd′​=xd​cosθ−xd+64​sinθ xd′​+64=xd+64​cosθ+xd​sinθ​
d ∈ [0, 16) 用 pos_t（时间帧）
d ∈ [16, 40) 用 pos_h（图像行号）
d ∈ [40, 64) 用 pos_w（图像列号）
代码里把 Q（16 头）和 K（2 头）合在同一个 Kernel里顺手旋完，避免 Decode 阶段（num_tokens = 1）多发一次 Kernel Launch 开销。

1个Block只能跑在一个SM上面，不能拆给多个SM（流式多处理器）
Block 线程块 对应一个SM
Warp 固定32个连续线程 SM的最小调度单位 32个线程步调一致，同一时钟周期执行一条指令
Thread 单个线程 对应1个CUDA core + 私有寄存器 最小执行个体
写GEMV要拆出512个Block，给个SM塞进多个Block。
Warp A 在等显存数据回来时，SM 的调度器零开销瞬间切换到 Warp B 去算。这叫延迟隐藏

// 每个 Block 4 个 Warp（128 线程），每个 Warp 负责输出矩阵的 1 行

__global__ void w4a16_gemv_kernel(
    const half* __restrict__ x,          // [K]
    const uint32_t* __restrict__ qweight,// [N, K / 8]
    const half* __restrict__ scales,     // [N, K / group_size]
    const half* __restrict__ bias,       // [N] or nullptr
    half* __restrict__ y,                // [N]
    int N,
    int K,
    int group_size) {

    const int lane = threadIdx.x & 31;          // 0..31
    const int warp_in_block = threadIdx.x >> 5; // 0..3
    const int row = blockIdx.x * 4 + warp_in_block;
    if (row >= N) return;

    const int k_packs = K >> 3;                 // K / 8
    const int num_groups = K / group_size;

    // 指向当前行的 qweight 和 scales 起点
    const uint32_t* qw_row = qweight + static_cast<int64_t>(row) * k_packs;
    const half* sc_row     = scales  + static_cast<int64_t>(row) * num_groups;

    float acc = 0.0f;
	for (int p = lane; p < k_packs; p += 32) {
        	const uint32_t packed = qw_row[p];
        	const int k0 = p * 8;
        	const float s = __half2float(sc_row[k0 / group_size]);

        #pragma unroll
        	for (int i = 0; i < 8; ++i) {
            		const float w = (static_cast<float>((packed >> (4 * i)) & 0xFu) - 8.0f) * s;
            		acc += w * __half2float(x[k0 + i]);
        }
    }// <--- 先出循环！
	acc = warp_reduce_sum(acc); // <--- 再规约一次，并接住返回值！
	if (lane == 0) {
        if (bias != nullptr) {
            acc += __half2float(bias[row]);
        }
        y[row] = __float2half(acc); // <--- 只有 lane 0 写回结果！
    }
    }
