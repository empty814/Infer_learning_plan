# Week 12 · 周三（8.13）：vLLM Scheduler源码 - 三个队列与状态转换

> 预计时间：60分钟｜类型：源码阅读

## 快速回顾（5分钟）
**Q：Selective batching和Iteration-level scheduling的核心区别是什么？**

> Selective batching只对decode阶段做continuous batching，prefill请求单独排队处理。Iteration-level允许prefill和decode在同一个iteration中混合执行，新请求的prefill可以和现有请求的decode同时进行。

---

## 精读材料（25分钟）
- 源码：`vllm/core/scheduler.py`
- GitHub: https://github.com/vllm-project/vllm/blob/main/vllm/core/scheduler.py
- **只读以下部分**：类的初始化（找到三个队列的定义）、`_schedule()` 或 `_schedule_default()` 函数的整体结构（理解三个队列处理顺序），以及状态转换相关的函数名

---

## 核心知识点（15分钟）

- **waiting队列**：存放新到达的请求，等待GPU资源做prefill
- **running队列**：存放正在decode的请求，每个iteration生成一个token
- **swapped队列**：存放因显存不足被抢占的请求，KV Cache暂存在CPU内存
- **状态转换**：waiting→running（资源充足时做prefill）、running→swapped（被抢占时）、swapped→running（资源恢复时swap back）
- **处理顺序**：先running（保证已开始的请求）→ 再swapped（恢复被抢占的）→ 最后waiting（新请求）

---

## 小任务（10分钟）
用文字描述一个请求的完整状态变化过程（箭头文字即可）：

```
新请求到达 → [___] 队列 → 被调度 → prefill计算 → [___] 队列 →
逐token decode → (若显存不足) → [___] 队列 → (显存恢复) →
回到 [___] 队列 → decode结束 → 返回结果
```

> 参考：waiting → running（prefill）→ running（decode）→ swapped（若被抢占）→ running（swap back）→ 完成

---

## 自测（5分钟）
**问题1**：vLLM scheduler处理三个队列的优先级顺序是什么？为什么？

> 优先处理running队列（保证已开始的请求不浪费之前的计算）→ 再处理swapped队列（这些请求已做了部分计算，恢复比重新开始更划算）→ 最后处理waiting队列（新请求）。

**问题2**：一个请求在什么情况下会从running转移到swapped？

> 当系统显存不足以容纳所有running请求的KV Cache时，scheduler会选择优先级较低的running请求进行抢占，将其KV Cache从GPU搬到CPU，请求从running转入swapped队列。

---

## 明日预告
明天深入vLLM的Preemption策略——recompute和swap两种方式的实现与选择逻辑
