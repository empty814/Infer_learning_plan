# Week 14 · 周二（8.26）：Tensor Parallelism（下）- Attention切分与通信量

> 预计时间：60分钟｜类型：计算推导

## 快速回顾（5分钟）
**Q：MLP层的TP切分为什么选Column Parallel + Row Parallel的组合，而不是都用Column Parallel？**

> Column+Row组合让两层之间无需通信（Column的输出按列分布，Row的输入按行分布，恰好匹配），一个MLP只需一次all-reduce。如果都用Column Parallel，第二层的输入形状不匹配，需要额外的all-gather通信。

---

## 精读材料（20分钟）
- 论文：Megatron-LM Section 3（Attention部分）
- **只读 Attention层的切分描述**（大约1-2段），以及all-reduce通信量的分析
- 重点关注：按head切分的原因、通信量公式的推导逻辑

---

## 核心知识点（15分钟）

- **Attention层TP切分**：Q/K/V按注意力头(head)维度切分，每卡负责 num_heads/TP_degree 个head
- **All-reduce通信量公式**：`2 × (p-1)/p × tensor_size`，其中p为TP degree
- **公式中的"2"**：all-reduce = reduce-scatter + all-gather，两阶段各通信(p-1)/p × data
- **TP=2时**：通信量 ≈ 1 × tensor_size；TP=8时：通信量 ≈ 1.75 × tensor_size（趋近2×）
- **TP太大反而变慢**：通信开销超过计算节省的时间（计算量以1/p线性减少，通信量近似不变）

---

## 小任务（10分钟）
计算all-reduce通信量（手算）：

假设 tensor_size = batch_size × seq_len × hidden_size = 1 × 2048 × 4096 个元素 = 16MB（fp16）

- TP=2：all-reduce通信量 = 2 × (1/2) × 16MB = ___
- TP=4：all-reduce通信量 = 2 × (3/4) × 16MB = ___
- TP=8：all-reduce通信量 = 2 × (7/8) × 16MB = ___

结论：TP从2增加到8，通信量增加了多少倍？

> 参考：TP=2: 16MB，TP=4: 24MB，TP=8: 28MB。通信量从16MB增到28MB，只增加了约1.75倍，但计算量减少了4倍（1/2→1/8）。

---

## 自测（5分钟）
**问题1**：为什么Attention层按head切分是天然的并行方式？

> 因为多头注意力中各head本身就是独立计算的，按head切分后每卡做的就是原始多头注意力中一部分head的完整计算，无需head间通信，只在最后输出投影后all-reduce。

**问题2**：为什么实践中TP通常不超过8（一个节点内的GPU数）？

> 两个原因：(1)TP需要频繁all-reduce，要求高带宽低延迟，只有节点内NVLink能满足；跨节点网络带宽低延迟高，会严重拖慢TP。(2)随TP增大，每卡计算量减小但通信量几乎不变，计算/通信比恶化，并行效率下降。

---

## 明日预告
明天学习Pipeline Parallelism，了解如何按层切分模型并用micro-batch流水线减少bubble
