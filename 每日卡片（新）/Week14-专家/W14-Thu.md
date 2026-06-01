# Week 14 · 周四（8.28）：Sequence Parallelism - 减少激活显存

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：PP的bubble ratio公式是什么？p=4, m=8时bubble ratio是多少？**

> 公式：(p-1)/(p-1+m)。p=4, m=8：3/(3+8) = 3/11 ≈ 27.3%。

---

## 精读材料（25分钟）
- 论文：*Reducing Activation Recomputation in Large Transformer Models* (Korthikanti et al., 2022)
- 参考：https://arxiv.org/abs/2205.05198 Section 4
- **只读 Section 4（Sequence Parallelism部分）**
- 重点关注：SP与TP如何配合、reduce-scatter + all-gather如何"免费"替代all-reduce、激活显存节省多少

---

## 核心知识点（15分钟）

- **无SP时的问题**：LayerNorm和Dropout每卡都存完整序列的激活，是TP中的显存浪费（TP只切了Attention和MLP的参数计算）
- **SP将序列维度切分**：每卡只负责序列的1/p片段的LayerNorm和Dropout
- **通信变换**：原来的all-reduce = reduce-scatter + all-gather，SP将它们拆开放在不同位置（TP区域前做all-gather，TP区域后做reduce-scatter）
- **总通信量不变**：SP只是把all-reduce拆开了，没有引入新通信
- **激活显存节省**：LayerNorm/Dropout部分从每卡存完整序列激活变为存1/p序列激活，节省(p-1)/p

---

## 小任务（10分钟）
计算激活显存节省：

假设 seq_len=4096, hidden=4096, TP=4, fp16：
- LayerNorm激活，无SP时每卡存多少：4096 × 4096 × 2B = ___MB
- 有SP时每卡存多少：(4096/4) × 4096 × 2B = ___MB
- 节省了多少：___MB（节省比例 = (p-1)/p = ___）

> 参考：无SP：32MB/卡，有SP：8MB/卡，节省24MB，节省比例75%。

---

## 自测（5分钟）
**问题1**：为什么SP不能单独使用，必须和TP配合？

> SP的序列切分依赖于TP已经将Attention和MLP按张量切分。SP需要在TP计算前做all-gather（把序列片段拼成完整输入给TP），TP计算后做reduce-scatter（把结果切回序列片段）。没有TP就不需要这种通信模式，SP也就失去了"搭便车"不增加通信的优势。

**问题2**：SP对推理（inference）有帮助吗？

> 有一定帮助但不如训练明显。推理时没有backward所以激活显存压力本就较小，但对长序列推理（seq_len很大时），SP仍能减少每卡的KV cache和中间激活的显存占用，对大batch长序列的prefill阶段有价值。

---

## 明日预告
明天学习Expert Parallelism，了解MoE模型如何利用EP在多卡间分布expert
