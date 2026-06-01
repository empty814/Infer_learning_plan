# Week 12 · 周一（8.11）：Orca论文 - Continuous Batching原理

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：上一阶段学过的PagedAttention核心思想是什么？**

> 将KV Cache的存储从连续内存改为分页管理（类似OS虚拟内存），每个Physical Block固定大小，通过logical→physical映射实现非连续存储，彻底解决内存碎片问题，使GPU显存利用率接近100%。

---

## 精读材料（25分钟）
- 论文：*Orca: A Distributed Serving System for Transformer-Based Generative Models* (Yu et al., OSDI 2022)
- 参考：https://www.usenix.org/conference/osdi22/presentation/yu
- **只读Abstract + Section 1 (Introduction) + Section 3 (Design) 的前半部分**，重点关注为什么Static Batching浪费严重、Iteration-level scheduling的核心思路

---

## 核心知识点（15分钟）
认真理解以下5个概念：

- **Static Batching的问题**：batch内所有请求必须等最长序列结束，短请求的padding浪费大量计算，GPU利用率仅约45%（极端情况）
- **Continuous Batching核心思想**：调度粒度从"整个batch生命周期"细化到"每一个decode iteration"
- **Iteration-level scheduling**：每个decode step结束后重新调度——完成的请求移出，新请求立即填入空出的slot
- **吞吐提升来源**：GPU不再为已完成请求做无用计算，空出slot立即被新请求填充
- **关键指标**：吞吐提升2-5x，同时不显著增加单请求延迟

---

## 小任务（10分钟）
手算Static Batching的GPU利用率：

假设一个batch有4个请求，生成长度分别为 **10、20、50、100 tokens**：
- 有效token计算量 = ___
- 总计算量（按最长补齐）= ___
- GPU利用率 = ___

> 参考答案：有效 = 10+20+50+100 = 180，总计算 = 4×100 = 400，利用率 = 180/400 = **45%**，超过一半计算浪费在padding。

---

## 自测（5分钟）
**问题1**：Continuous batching为什么叫"iteration-level" scheduling？

> 因为调度决策的粒度是每一个decode iteration（每生成一个token后），而不是整个batch的生命周期。每个iteration结束后，系统检查哪些请求已完成（可移出），哪些新请求可以加入（填充空slot）。

**问题2**：Continuous batching能提升吞吐，对单请求延迟有什么影响？

> 影响很小甚至没有——请求不需要等batch凑齐就能开始处理（减少排队时间），且不需要等同batch其他请求完成就能返回结果。主要提升的是系统整体吞吐量。

---

## 明日预告
明天深入Orca实验数据：Selective batching vs Iteration-level scheduling在不同workload下的表现差异
