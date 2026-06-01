# Week 12 · 周二（8.12）：Orca论文(下) - 实验数据与设计选择

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：Static batching中4个请求生成长度为10/20/50/100 tokens，GPU利用率是多少？**

> 有效计算 = 180 token-steps，总计算 = 4×100 = 400 token-steps，利用率 = 45%。

---

## 精读材料（20分钟）
- 论文：*Orca* OSDI 2022
- **只读 Section 3 后半部分（Selective batching部分）+ Section 5 Evaluation（重点看Table 2和Figure中的吞吐对比曲线）**
- 重点关注两种batching策略在短/长序列混合workload下的性能差异

---

## 核心知识点（15分钟）

- **Selective batching**：只对decode阶段做continuous batching，prefill请求单独处理——实现简单但prefill阶段仍有限制
- **Iteration-level scheduling**：prefill和decode请求可在同一个iteration中混合执行——更激进，吞吐更高
- **短序列workload**：两种方法差异不大，因为prefill本身很快
- **长序列混合workload**：iteration-level明显优于selective，长prefill不会阻塞其他decode
- **吞吐提升范围**：2-5x，受workload的序列长度方差影响，方差越大提升越大

---

## 小任务（10分钟）
设计一个思想实验（文字描述即可，无需画图）：

假设workload是 90%短请求（输出<50 tokens）+ 10%长请求（输出>500 tokens），描述selective batching的主要瓶颈在哪里：

> 参考：selective batching中，10%的长请求在做prefill时独占GPU，90%的短decode请求被迫等待。当长请求数量聚集时，GPU会出现周期性的"stall"，短请求的TPOT出现尖峰。Iteration-level可以把长prefill和短decode混合调度，消除这个问题。

---

## 自测（5分钟）
**问题1**：在什么workload下，selective batching和iteration-level的性能差距最大？

> 当workload中有大量长序列请求时差距最大。长prefill会独占GPU导致decode被阻塞，而iteration-level可以把长prefill拆开与decode交替执行。

**问题2**：Orca的吞吐提升主要受什么因素影响？

> 主要受workload的序列长度分布影响。序列长度方差越大（即长短请求混合越明显），提升越大；如果所有请求长度接近，提升相对较小。

---

## 明日预告
明天进入vLLM源码，学习scheduler.py中三个队列的设计与状态转换逻辑
