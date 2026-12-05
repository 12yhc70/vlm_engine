1. 问题背景（为什么不用现成的 safetensors / PyTorch 直接加载？）
原始 Qwen2.5-VL-3B-Instruct 权重约 7.5 GB（BF16），直接放 RTX 4060 8 GB 显存直接 OOM。
目标：跳过已由 TensorRT 部署的视觉编码器（visual.*），将 36 层 LLM 打包为单一 256 字节对齐的自定义二进制文件 VLMW4A16（1.912 GiB，压缩比 ~3.2×），在 C++ 端实现极速、零显存碎片加载。
2. 二进制协议设计（weight_format.hpp）
三段式布局：
WeightFileHeader（固定 256 B，static_assert 校验）：Magic "VLMW4A16"、版本、对齐粒度 + 完整模型超参（vocab/hidden/inter/layers/GQA/mrope_section/special_tokens），实现单文件自描述（无需额外解析 config.json）。
TensorEntry[686]（每项固定 128 B）：张量名、TensorDType、逻辑/物理 shape、group_size、绝对偏移 data_offset、字节数 nbytes。
Data Section：686 个张量全部按 256 字节对齐排布。256字节对齐可以满足GPU cudaMalloc 纹理/缓存行对齐和后续 CUDA 算子 uint4/float4（128-bit）向量化指令的硬件对齐要求。
3. C++ 工程优化要点（WeightLoader）
单次 cudaMalloc 整块显存池：用 RAII DeviceBuffer<uint8_t> 一次性分配 1.912 GiB，避免 686 次零散 cudaMalloc 产生碎片；各张量直接通过 gpu_base + (data_offset - data_section_offset) 零拷贝切片，天然 256B 对齐。
64 MB Pinned Memory（锁页内存）流式上传：用 cudaMallocHost 申请 64 MB 缓冲分块 ifstream → cudaMemcpy，主机内存峰值从 2 GB 降到 64 MB，同时走满 PCIe DMA 通道。
4. 实测验收数据
类型安全封装：提供 get_ptr<T>(name, expected_dtype) 防止精度误读，以及 get_w4_linear(prefix) 一键获取 {qweight, scales, bias}。
686 个张量全部 ptr % 256 == 0 校验通过；
GPU 显存池 1.912 GiB（实际显存增量 1.914 GiB / 7.996 GiB），加载耗时 1.352 s（1.414 GiB/s）；
252 个线性层 W4A16 量化权重 CosSim 均值 0.992112。
5. 面试高频 Q&A
为什么用 cudaMallocHost 分块拷，而不是 std::vector 一次读完再 cudaMemcpy？（省掉 2 GB CPU 内存峰值，且普通 pageable 内存需要先被驱动二次拷贝到内部 pinned 缓冲，直接用 64 MB Pinned 零二次拷贝、DMA 更快。）
tie_word_embeddings = true 在加载器里怎么体现？（lm_head 复用了 model.embed_tokens.weight（593 MB FP16），省掉一份 593 MB 显存。）
