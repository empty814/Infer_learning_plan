# Week 12 · 周四（8.14）：vLLM Scheduler - Preemption策略

> 预计时间：60分钟｜类型：源码阅读

## 快速回顾（5分钟）
**Q：vLLM scheduler的三个队列分别存放什么状态的请求？**

> waiting：新到达、尚未做prefill的请求；running：已完成prefill、正在逐token decode的请求；swapped：因显存不足被抢占、KV Cache已搬到CPU的请求。

---

## 精读材料（25分钟）
- 源码：`vllm/core/scheduler.py` 中的preemption相关逻辑
- **只读**：`_preempt()` 函数（或相关preemption实现）、`can_allocate()` 函数的调用位置、以及preemption策略的选择逻辑（找到决定用swap还是recompute的条件判断）
- 重点关注：触发条件、两种策略的实现差异

---

## 核心知识点（15分钟）

- **Preemption触发条件**：running队列中的请求需要分配新的physical block但block manager无法满足（`can_allocate()` 返回False）
- **Recompute策略**：直接释放被抢占请求的所有KV Cache blocks，请求回到waiting队列，下次被调度时重新做完整prefill
- **Swap策略**：将被抢占请求的KV Cache blocks从GPU复制到CPU内存，请求进入swapped队列，恢复时再从CPU搬回GPU
- **默认用recompute的原因**：PCIe带宽有限（通常16-64 GB/s），大量KV Cache搬运会成为瓶颈，且阻塞GPU计算
- **Swap更适合的场景**：请求已生成很长的输出（重新prefill代价高于搬运代价）

---

## 小任务（10分钟）
手算对比：一个请求已生成500 tokens，判断用哪种策略更合理。

假设：
- KV Cache大小 ≈ 500 tokens × 2(K+V) × 32 layers × 128 head_dim × 32 heads × 2B = **500×2×32×128×32×2 / 10^9 ≈ 0.26 GB**
- PCIe有效带宽 ~25 GB/s，swap传输时间 = 0.26 / 25 ≈ **10ms**
- prefill 500 tokens假设需要约 **50ms**

结论：此场景下用 **swap** 更合理（搬运10ms < 重算50ms）

---

## 自测（5分钟）
**问题1**：vLLM默认使用哪种preemption策略？为什么？

> 默认使用recompute策略。PCIe带宽有限（16-64 GB/s），对于典型大小的KV Cache，搬运时间可能比重新计算更长，且搬运期间占用PCIe带宽影响其他数据传输。

**问题2**：`can_allocate()` 返回False意味着什么？后续发生什么？

> 意味着block manager无法为当前请求分配新的physical block（GPU显存中的KV Cache存储单元已满）。后续scheduler触发preemption：选择优先级最低的running请求，根据配置策略释放其占用的blocks，将其移出running队列。

---

## 明日预告
明天学习Chunked Prefill——长prefill如何阻塞decode，以及拆分chunk的解决方案
