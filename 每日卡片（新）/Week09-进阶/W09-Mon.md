# Week 9 · 周一（7.21）：FlashAttention-3与Flash Decoding

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解FA v3针对H100硬件的优化策略，以及Flash Decoding如何解决decode阶段的并行度瓶颈

---

## 快速回顾（5分钟）

**问题**：FA v2相比FA v1的三个核心改进分别是什么？硬件利用率从多少提升到多少？

> 三个改进：(1) 交换循环顺序（外Q内KV），output写回从N/Bc次减少到1次；(2) 减少非matmul FLOPs，推迟rescale到最终做一次除法；(3) 改进warp并行（4个warp处理Q的不同行，无需通信）。利用率从25-40%提升到50-73%，速度约提升2x。

---

## 精读材料（20分钟）

**FA v3**（10分钟）：Flash-Decoding博客 https://crfm.stanford.edu/2023/10/12/flashdecoding.html 中关于decode瓶颈的分析部分（前半部分）

**Flash Decoding**（10分钟）：同一博客的后半部分（split-K方案）

- **只需读**：decode阶段并行度不足的问题描述 + split-K的直觉解释
- 重点关注：为什么Q只有1个token时FA的并行度不够？split-K是在哪个维度切分的？

---

## 核心知识点（15分钟）

**FA v3要点**：
- **Warp Specialization**：producer warp专做数据搬运（TMA），consumer warp专做计算（WGMMA），两者异步overlap；类比CPU prefetch
- **Software Pipelining**：三级流水——同时load(i+2), softmax(i+1), matmul(i)，让计算单元和内存通道始终保持工作
- **FP8支持**：matmul可用FP8（速度快2x），但softmax必须保持FP32（exp操作动态范围大）

**Flash Decoding要点**：
- **Decode时的问题**：Q只有1个token，外循环Q只有1次，并行度 = batch×num_heads（如32），远少于A100的108个SM
- **split-K策略**：将KV的seq_len维度切成k_splits段，每段用一个thread block独立计算partial attention
- **并行度提升**：batch×heads×k_splits（如1×32×16 = 512，远超108 SM）
- **Reduce阶段**：每段输出(partial_O, partial_max, partial_sum)，最后用online softmax合并公式reduce，数学精确

---

## 小任务（10分钟）

**计算并行度对比**：设batch=4, num_heads=32, seq_len=8192, A100有108个SM。标准FA的并行度是多少？Flash Decoding用k_splits=16时的并行度是多少？

> 参考答案：标准FA：batch×heads = 4×32 = 128 blocks（略超过108 SM，尚可但不足）。Flash Decoding：4×32×16 = 2048 blocks（约19x超订，充分利用GPU）。

---

## 自测（5分钟）

**问题1**：FA v3的warp specialization和FA v2的warp并行有什么本质区别？

> FA v2的warp并行是让不同warp做相同类型的工作（都在计算attention的不同行，属于数据并行）。FA v3的warp specialization是让不同warp做不同类型的工作——producer warp专职搬数据，consumer warp专职做计算，利用H100的异步特性让两者overlap执行（属于流水线并行）。

**问题2**：Flash Decoding的split-K reduce阶段如何保证数学精确？

> 每段KV上的attention计算本质上是online softmax的一个"block"，每段独立得到局部(max, sum, output)。然后通过online softmax的合并公式（统一到全局max下rescale再相加）就能得到精确的全局attention结果。数学上完全等价于不切分，没有任何近似。

---

## 明日预告
明天深入学习MLA的完整架构，理解低秩latent投影如何实现60倍压缩同时保持模型质量。
