# Week 15 · 周五（9.5）：分布式推理总结 - 并行策略选型决策树

> 预计时间：60分钟｜类型：综合总结

## 快速回顾（5分钟）
**Q：DeepSeek-V3部署时为什么要将Attention部分用TP、MoE部分用EP，而不是统一用一种并行策略？**

> Attention需要频繁all-reduce（每层都要），TP的高带宽NVLink适合；MoE的expert相对独立，EP通过all-to-all分发token，通信频率较低且expert数量多（256个）必须跨多节点分布，EP是天然选择。两种并行策略各自发挥优势。

---

## 精读材料（20分钟）
- 回顾本周（D99-D103）所有内容
- 重新阅读D103中并行策略决策树的描述
- **重点**：建立从"模型特征"到"并行策略选择"的完整决策逻辑

---

## 核心知识点（15分钟）

- **决策树根节点**：模型放得下单卡吗？→ Yes: 不需要模型并行 → No: 继续判断
- **Dense模型多卡**：优先TP(节点内，NVLink)，跨节点加PP
- **MoE模型多卡**：expert用EP分散，attention用TP，跨节点用PP
- **通信优化checklist**：NVLink for TP，overlap通信计算，量化通信(FP8 all-reduce)，SP减少激活显存
- **实际部署还需考虑**：batch size、延迟要求、显存预算、成本

---

## 小任务（10分钟）
回答：如果延迟要求极低（如<100ms首token），应该如何调整策略？（列举3-4条具体措施）

> 参考：(1)减小PP degree——PP有bubble导致延迟增加；(2)增大TP degree——减少每卡计算量降低延迟；(3)不使用CPU offload——offload延迟太高；(4)prefill阶段用更多卡并行降低首token延迟；(5)使用量化(INT8/FP8)减少计算量和通信量。

---

## 自测（5分钟）
**问题1**：70B Dense模型，2个节点每节点8张H100(80GB)，最优并行方案是什么？

> TP=8（每节点内，NVLink互联），PP=2（两节点间，InfiniBand通信）。每个pipeline stage约35B=70GB权重，TP=8后每卡约8.75GB权重，加上KV cache和激活绰绰有余。

**问题2**：EP和TP能否同时用在同一个expert上？什么时候需要这样做？

> 可以。当单个expert太大放不下单卡时，需要对单个expert内部做TP切分。例如：一个MoE层有16个expert，EP=4（每卡4个expert），但每个expert有10B参数放不下单卡，则对每个expert做TP=2，总共需要4×2=8张卡。这种EP+TP混合在超大规模MoE中会出现。

---

## 明日预告
周六深度实操：通信量计算练习 + 闭卷回顾分布式推理模块的核心知识
