# Week 14 · 周三（8.27）：Pipeline Parallelism - Bubble Ratio计算

> 预计时间：60分钟｜类型：计算推导

## 快速回顾（5分钟）
**Q：all-reduce通信量公式是什么？TP=4时通信量是tensor_size的多少倍？**

> 公式：2 × (p-1)/p × tensor_size。TP=4时：2 × 3/4 = 1.5倍tensor_size。

---

## 精读材料（20分钟）
- GPipe论文：https://arxiv.org/abs/1811.06965（Abstract + Figure 2的pipeline图）
- 备选：PipeDream博客或NVIDIA的PP教程
- **只需理解**：pipeline分段的基本思想、bubble是什么、1F1B调度的核心作用

---

## 核心知识点（15分钟）

- **Pipeline Parallelism**：将模型按层切成p段(stage)，每段放一张卡，用micro-batch流水线执行
- **Bubble ratio公式**：`(p-1) / (p-1+m)`，其中p=pipeline stages数，m=micro-batch数
- **m越大bubble越小**：但总延迟(latency)越大（需要等所有micro-batch完成）
- **1F1B调度（One Forward One Backward）**：流水线满后交替执行forward和backward，减少同时存储的激活数量：从O(m)降为O(p)
- **PP的通信量很小**：只传递层间激活，适合跨节点部署

---

## 小任务（10分钟）
计算bubble ratio（手算）：

- p=4, m=4：bubble ratio = (4-1)/(4-1+4) = 3/7 ≈ ___
- p=4, m=8：bubble ratio = 3/11 ≈ ___
- p=4, m=16：bubble ratio = 3/19 ≈ ___

如果要让bubble ratio < 5%，p=4时m至少要多少？

> 参考：m=4: 43%，m=8: 27%，m=16: 16%。要<5%：3/(3+m)<0.05 → m>57，即m至少58。

---

## 自测（5分钟）
**问题1**：为什么PP适合跨节点而TP适合节点内？

> PP每个stage之间只需传递一次层间激活（通信量小且频率低），对带宽和延迟要求不高，适合用跨节点的InfiniBand。而TP每层都需要all-reduce（通信频繁且量大），需要节点内NVLink的高带宽低延迟。

**问题2**：1F1B调度相比GPipe的全forward再全backward有什么优势？

> GPipe需要同时存储所有m个micro-batch的全部中间激活（要等所有forward做完才开始backward），显存占用为O(m)。1F1B交替执行后，每个stage同时存储的激活数量最多为p个，显存占用从O(m)降为O(p)。

---

## 明日预告
明天学习Sequence Parallelism，了解SP如何减少激活显存而不增加通信
