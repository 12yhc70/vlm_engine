1、问题背景与瓶颈定位
场景：Qwen2.5-VL-3B Decode阶段每次只生成1个token，36层×7个线性层（共252次）全部是GEMV（矩阵×向量），属于典型的Memory-Bound（访存密集型）算子，瓶颈在显存带宽而非算力。
目标：把权重压缩为INT4（Group=128，对称量化 +8 偏移），在GPU寄存器内实现Fused Dequant + GEMV（不把解压后的FP16权重写回显存），把显存读取量压到FP16的大约1/4。
2、显存布局与数学约定
画清4个张量的形状与对齐约束：
qweight：uint32_t[N,K/8]（256B对齐，沿K维小端序每8个4-bit打包进一个uint32_t）
scales : half[N,K/128](每128列共享一个FP16 scale)
x : half[K], y : half[N]
反量化公式：w^=(nibble−8)⋅s 选 +8 对称偏移可以省掉 qzeros 显存读取与解包开销
3、线程映射与核心算法
Grid / Block / Warp映射：1个Warp（32线程）负责输出矩阵的1行，每Block 4个Warp（128线程）, gridDim = ceil（N / 4）,确保N =2048/11008时拆出512~2752个Block 打满RTX4060的24个SM
合并访存：用 for (int p = lane; p < k_packs; p += 32)（解释为什么不能用 if (p % 32 == lane)——会触发 31/32 线程空闲的 Warp Divergence），32 个线程同拍读取连续 32 × 4 B = 128 B（恰好 1 条完整缓存行）。
零共享内存规约：用 __shfl_down_sync 5 步二叉树折叠把 32 个线程的 FP32 局部和 acc 聚到 lane == 0 再写回 y[row]。

V1版本 1Warp/行+uint32读权重+逐个读half q_proj[2048*2048](102.7GB/s) gate_proj[11008*2048](192.3GB/s) down_proj[2048*11008] (186.9GB/s)
V2版本 权重+激活全改uint4(每步32权重) q_proj[2048*2048](84.3GB/s) gata_proj[11008*2048](100.7GB/s) down_proj[2048*11008]
(102.4GB/s)
V1.5版本 保留uint32权重+uint4读x+位移去整除+外提scale q_proj[2048*2048](193.7GB/s) gata_proj[11008*2048](273.3GB/s) down_proj[2048*11008](286.7GB/s)

V2版本比V1版本慢了一半 V1.5版本上涨了1.5~2.8倍
1、V2一次展开32个权重导致寄存器暴涨 → SM Occupancy下降，同时x_vec8[v*4]造成相邻线程64字节跨步读x（L1 缓存行事务暴增 4×）;
2、V1.5保留了V1轻量的uint32_t权重读取（保住高Occupancy与128B合并访存），同时把x合并为128-bit uint4读取、用p>>4替代慢速整数除法、用乘法分配律把scale外提（减少7/8的scale乘法），彻底打穿算子瓶颈进入 L2 缓存极限速度。

踩坑记录
坑 1：cudaStreamNonBlocking 跨流数据竞争
现象：同一输入偶发 CosSim 从 1.0 掉到 0.94；
原因以及解决方法：d_x.copy_from_host() 走默认 Stream 0，而 Kernel 跑在 cudaStreamNonBlocking 流上，导致非阻塞流没有等待Stream 0的H2D拷贝完成就提前抢跑读到了脏显存。最后我把拷贝改成cudaMemcpyAsync(...,Stream)放进同一条流，靠流内FIFO顺序保证同步，问题消失。
规则1：cudaMemcpy（普通内存H2D）对CPU并非严格等到GPU写完才返回：对小块pageable内存(比如22KB的h_x)，CUDA驱动把它拷进内部暂存区后就立刻把控制权还给 CPU，真正的 GPU DMA 仍在 默认流（Stream 0） 上异步进行。
规则2：cudaStreamNonBlocking 显式打破了与 Stream 0 的隐式同步：普通流（cudaStreamDefault）会自动等 Stream 0 清空再执行，但 NonBlocking 流为了追求多流并发性能，完全不等 Stream 0！

坑 2：C++/CUDA 编译边界隔离
.cuh 只暴露普通 C++ launch_xxx 函数声明，把 __global__ 隐藏在 .cu 匿名命名空间内，避免 MSVC cl.exe 解析 .cpp 时报语法错。

Q&A
为什么 W4A16 GEMV 用 float 累加而不用 half？（防溢出 + 防大数吃小数）
FP16 只有 5 位指数，最大值仅 65504。像 down_proj 有 K = 11008 项乘加，或者 RMSNorm 做 2048 项平方和，中间值极易超过 65504 变成 Inf。
防大数吃小数（Swamping / 精度丢失）：FP16 只有 10 位尾数。当累加和 acc 涨到 2048 附近时，相邻两个可表示浮点数的间隔（1 ULP）已经变成 2.0；此时再往里加一个 0.3 的小项，会直接被舍入吞掉变成 +0，几千项累加完误差巨大。

为什么 128-bit 向量化不是越宽越好？
寄存器压力打爆了 Occupancy（SM 驻留度）：V2 一次循环在寄存器里同时展开 32 个 INT4 权重 + 4 个 uint4 激活值 + 大量临时 float，单线程寄存器暴增，导致每个 SM 能同时驻留的 Warp 数大幅下降，显存延迟藏不住了（Latency Hiding 失效）。
引发激活值 x 的 64 字节跨步访存：V2 中相邻线程 lane 和 lane+1 读 x 间隔 4 个 uint4 = 64 字节，一个 Warp 一拍跨越 16 条 L1 缓存行，L1 缓存事务暴增 4 倍。
破局思路（V1.5）：保留轻量的 uint32 读权重（32 线程正好凑满 128 字节 = 1 条完整缓存行，且保住高 Occupancy），只把 x 改成 uint4（16B 连续无空洞）、用 p >> 4 干掉慢速整数除法、用乘法分配律把 scale 外提（减少 7/8 的乘法）——最终实测从 100 GB/s 暴涨到 286 GB/s

为什么 down_proj 测出 286 GB/s 超过 RTX 4060 的 256 GB/s GDDR6 带宽？（单层 11.5 MB 命中 Ada 架构 24/32 MB L2 Cache，说明算子自身已无计算/指令瓶颈）
没算错，是因为 L2 Cache 命中！
down_proj [2048 × 11008] 量化成 INT4 后，整个权重 + scales 总共只有 ~11.5 MB；而 RTX 4060（Ada Lovelace 架构）配备了 24 MB / 32 MB 的超大 L2 Cache。
Benchmark 连续循环测 200 次同一个矩阵时，第 1 次之后全部命中片上 L2 Cache（L2 带宽远高于 GDDR6 的 256 GB/s）。
