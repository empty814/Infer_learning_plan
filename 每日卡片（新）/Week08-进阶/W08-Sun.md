# Week 8 · 周日（7.20）：FA3与Flash Decoding预习 + 综合总结

> 预计时间：180分钟

---

## 概念学习（60分钟）

### FA v3概览学习（30分钟）

阅读FlashAttention-3论文（Shah et al., 2024）Abstract + Introduction：https://arxiv.org/abs/2407.08691

FA v3的三大优化方向（理解即可，不需要深入推导）：

1. **Warp Specialization（warp特化）**：
   - 将warp分为producer warp（负责数据搬运，通过TMA从HBM→SRAM）和consumer warp（负责计算，通过WGMMA做matmul）
   - 两种工作overlap执行，隐藏memory latency；类比CPU的prefetch

2. **Software Pipelining**：
   - 三级pipeline：load(i+2), softmax(i+1), matmul(i) 同时进行
   - 当GPU在计算第i个block的matmul时，同时在做第i+1个block的softmax，并加载第i+2个block的数据

3. **FP8 Attention**：
   - QK^T用FP8输入，累加器FP32
   - softmax必须保持FP32（exp的动态范围大，FP8精度不够）
   - 挑战：P×V时P需要从FP32量化回FP8，精度损失的关键点
   - 解决：incoherent processing（对Q/K做随机正交变换使S矩阵元素更均匀）

思考：FA v2和FA v3对warp的使用方式有何本质区别？

> FA v2让不同warp做相同类型的工作（都计算attention的不同行），属于数据并行。FA v3让不同warp做不同类型的工作（producer vs consumer），属于流水线并行，充分利用H100的异步硬件特性。

### Flash Decoding预习（30分钟）

阅读Flash-Decoding博客（Tri Dao）：https://crfm.stanford.edu/2023/10/12/flashdecoding.html

理解以下问题：
1. Decode阶段Q的shape是什么？与prefill阶段有何不同？
2. 为什么标准FA在decode时并行度不够？
3. Flash Decoding的split-K策略是什么意思？

> 要点：Decode时Q只有1个token，Q shape = (batch, num_heads, 1, d)，外循环Q只有1次迭代，并行度 = batch×num_heads（如32个thread blocks），远少于GPU的108个SM。Flash Decoding沿KV的seq_len维度切分（split-K），多个thread blocks并行处理不同片段的KV，最后reduce合并。

---

## 综合思考（30分钟）

**问题1**：FA v1、FA v2、FA v3分别解决了什么层次的问题？为什么不能用一个版本解决所有问题？

> 参考思路：FA v1解决了算法层面的IO问题（将N×N矩阵的HBM访问降到O(N²d²/M)）；FA v2解决了实现层面的计算效率问题（减少了不必要的HBM写入和非matmul FLOPs，改善了warp级并行）；FA v3解决了硬件层面的异步执行问题（专门利用H100的TMA和WGMMA异步特性）。每个版本的改进都需要前一版本作为基础，且越靠后的优化越依赖特定硬件，泛用性逐渐降低。

**问题2**：如果seq_len从4096增加到32768，FlashAttention的IO节省比例是否变化？为什么？

> 参考思路：IO节省比例 = 标准IO/FA IO = O(N²) / O(N²d²/M)，与N无关，只与d、M相关。因此随着seq_len增加，两者的IO都按N²增长，加速比保持相对稳定。但注意：N越大时，FA的绝对IO节省越大（以GB计），对长序列的收益更显著。

**问题3**：FA v2在warp级别将4个warp分配给Q的不同行，这样设计的前提条件是什么？如果Q的行数不是4的倍数会怎样？

> 参考思路：前提条件是Br（Q block的行数）必须足够大，至少能被4整除，每个warp分到足够的行来做有效的WGMMA计算（矩阵乘需要最小tile size）。如果Q行数不是4的倍数，需要做padding（用0填充到4的倍数），确保每个warp都有工作可做，但padding的行对应的输出会被mask掉。实际实现中FA v2的block size设计就考虑了这个对齐要求。

---

## Week 8 总结（30分钟）

请完成以下填空框架：

**本周核心概念**：
- 标准attention为什么是memory-bound：____
- N×N矩阵是瓶颈的根源：seq=8192, 32heads时S矩阵占____
- Tiling策略的核心：将____分成blocks，每个block在____中完成计算
- SRAM约束决定的block size：Bc = ____
- Online Softmax两块合并公式：l_new = ____
- FA v1 IO复杂度：____，比标准attention的O(N²)更优
- FA v2相比v1的循环改变：外循环从遍历____改为遍历____，output写回从____次减少到____次
- FA v3的核心硬件特性：Warp Specialization利用了H100的____和____

**重要数字**：
- N=8192, d=128, FP16时，单head的标准attention IO ≈ ____MB
- 相同参数下FA v1 IO ≈ ____MB，IO加速比 ≈ ____x
- FA v2将A100利用率从____提升到____
- FA v3在H100上的FP8 attention吞吐量约为FP16的____倍

**本周最重要的认知**：
（用1-2句话描述）

**本周疑问**：
（记录仍未清楚的问题）

---

> 参考答案：
> memory-bound：算术强度低（≈d≈128），低于A100拐点156 FLOP/Byte
> 4GB（32×8192×8192×2B）
> Q/K/V；SRAM内
> M/(4d)
> e^(m_1-m_new)×l_1 + e^(m_2-m_new)×l_2
> O(N²d²/M)
> KV → Q；N/Bc次 → 1次
> TMA（Tensor Memory Accelerator）和WGMMA（Warpgroup Matrix Multiply-Accumulate）
> 数字：~544MB；~77MB；~7x；25-40% → 50-73%；2x
