# Week 18 · 周二（9.23）：vLLM Scheduler精读 - 三队列调度逻辑

> 预计时间：60分钟｜类型：源码精读

## 快速回顾（5分钟）
**Q：vLLM中同时有10个新请求和5个正在decode的请求，scheduler如何决定执行顺序？**

> Scheduler优先保证running队列中正在decode的5个序列继续执行（避免抢占浪费之前的计算），然后用剩余资源从waiting队列中选取新请求做prefill。如果GPU资源不足以容纳所有running序列，才会触发preemption。顺序：running > swapped > waiting。

---

## 精读材料（25分钟）
- vLLM源码：`vllm/core/scheduler.py`
- **只读以下函数**：`_schedule_default()`（整体结构）、`_schedule_running()`（重点：can_append_slots判断和preemption触发）、`_schedule_waiting()`（can_allocate判断）
- 重点：理解每步的资源判断条件，以及preemption何时触发、如何选择

---

## 核心知识点（15分钟）

- **三个队列优先级**：running > swapped > waiting，保证已开始的请求不饿死
- **running队列处理**：检查每个seq_group是否can_append_slots()（当前block有空位写新token的KV），资源不足时触发preemption
- **swapped队列处理**：尝试把之前被换出的seq_group换回GPU（can_swap_in()），需要足够的GPU block
- **waiting队列处理**：尝试为新请求分配初始blocks（can_allocate()），成功则从waiting移到running开始prefill
- **Budget机制**：num_batched_tokens和num_seqs的预算限制，防止一次step处理太多导致OOM

---

## 小任务（10分钟）
解释：can_append_slots()检查的是什么条件？（文字描述）

> 参考：检查当前序列最后一个physical block是否还有空闲slot可以写入新token的KV cache。如果当前block已满，还需要检查是否有空闲的physical block可以分配一个新block。如果使用了CoW（多个seq共享block），还需要检查是否有足够的block做copy。本质是判断"能否为这个序列的下一个decode token分配KV存储空间"。

---

## 自测（5分钟）
**问题1**：为什么running队列的优先级最高，要先处理？

> 因为running中的序列已经完成了prefill，正在逐token生成。如果不优先保证它们继续执行，之前的计算就白费了。而且decode每次只需要处理1个token，资源消耗很小。优先running可以最大化已投入资源的回报，减少请求的端到端延迟。

**问题2**：Preemption的swap和recompute策略各自的优劣是什么？

> Swap：将KV cache从GPU搬到CPU内存保存。优点是恢复时直接搬回无需重新计算；缺点是需要CPU内存空间、PCIe传输有延迟。Recompute：直接丢弃KV cache释放GPU block，恢复时需要重新做prefill计算所有历史token的KV。短序列适合recompute，长序列适合swap。

---

## 明日预告
明天精读BlockManager，理解KV Cache的物理块分配、append和释放的完整生命周期
