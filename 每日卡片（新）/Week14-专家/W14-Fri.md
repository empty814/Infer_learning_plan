# Week 14 · 周五（8.29）：Expert Parallelism - MoE模型的分布式部署

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：SP的序列切分如何做到不增加总通信量？**

> 原来的all-reduce = reduce-scatter + all-gather（两阶段各(p-1)/p × data），SP只是把这两个阶段拆开放在不同位置执行（TP区域前做all-gather，TP区域后做reduce-scatter），并没有引入新通信，总量不变。

---

## 精读材料（25分钟）
- 论文：*Switch Transformers: Scaling to Trillion Parameter Models* (Fedus et al., 2022) — Abstract + Section 2
- 参考：https://arxiv.org/abs/2101.03961
- **只读 MoE结构介绍和EP并行策略部分**
- 重点关注：路由机制、EP的数据流、all-to-all通信的必要性、负载均衡问题

---

## 核心知识点（15分钟）

- **MoE结构**：每层有N个expert，路由器(router)为每个token选择top-k个expert（如k=1或2）
- **Expert Parallelism**：将N个expert分到多张卡，每卡放N/EP_degree个expert
- **All-to-all通信**：token需要发送到其被路由到的expert所在的卡，计算后再发回——需要两次all-to-all
- **负载均衡问题**：热门expert处理过多token导致延迟瓶颈和显存溢出
- **EP vs TP的选择**：参数多expert多用EP，单expert很大用TP切分单个expert

---

## 小任务（10分钟）
解释：为什么EP需要all-to-all而不是all-reduce？（文字描述即可）

> 参考答案：EP中每个token要发送到不同的目标卡（取决于router的决策），不同token的目的地不同，这是一种"每卡发不同数据到不同卡"的通信模式，正是all-to-all的语义。而all-reduce是所有卡对相同位置数据做归约，不适用于路由分发场景。

---

## 自测（5分钟）
**问题1**：capacity factor设为1.25意味着什么？

> capacity factor定义每个expert能处理的最大token数 = (总token数/expert数) × capacity_factor。设为1.25意味着每个expert最多处理理想均匀情况下1.25倍的token数，超出的token会被丢弃或重路由。这限制了最坏情况下的显存和计算开销。

**问题2**：DeepSeek-V3用了256个expert，为什么用多个小expert而不是少量大expert？

> 好处：(1)路由更细粒度，每个expert可以更专精；(2)EP时每卡expert多，负载更容易均衡；(3)单expert小意味着不需要对单expert再做TP切分，简化了并行策略。

---

## 明日预告
周六深度实操：画矩阵切分图、计算各种并行策略的通信量、分析DeepSeek-V3的部署架构
