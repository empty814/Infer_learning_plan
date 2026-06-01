# Week 19 · 周二（9.30）：SGLang Overlap Scheduling - 消除GPU等待

> 预计时间：60分钟｜类型：源码精读

## 快速回顾（5分钟）
**Q：为什么evict后要做节点合并？不合并会怎样？**

> 合并是为了维护Radix Tree的压缩特性——每个内部节点必须有>=2个子节点（否则可以和唯一子节点合并成一条边）。不合并的话：(1)树的深度不必要增加，match操作需要更多跳转；(2)浪费内存存储无意义的中间节点；(3)后续insert时的split逻辑更复杂。合并操作：将父边的token_ids和子边的token_ids拼接，kv_indices也拼接，删除中间节点。

---

## 精读材料（25分钟）
- SGLang源码：Scheduler中的overlap相关逻辑（`scheduler.py`的`event_loop_normal()`）
- 论文：[SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- **关注**：准备下一个batch的逻辑何时触发，双缓冲（double buffering）机制的实现

---

## 核心知识点（15分钟）

- **问题背景**：标准流程是"CPU准备输入 → GPU计算 → CPU处理输出 → CPU准备下一个输入 → ..."，CPU准备阶段GPU完全idle（通常1-5ms，对高并发服务影响显著）
- **Overlap核心思想**：GPU执行batch_i时，CPU同时准备batch_{i+1}的输入。GPU完成后可以立即开始下一个batch，消除等待
- **双缓冲机制**：维护两份输入buffer，GPU用buffer_A计算时CPU往buffer_B写数据，交替使用
- **CPU准备工作**：取新请求并tokenize、做RadixCache prefix matching、调用BlockManager分配physical blocks、构建input_ids/positions/attn_metadata tensor、H2D copy
- **与Chunked Prefill配合**：decode batch执行期间（约10ms），CPU可以为waiting中的prefill请求做prefix matching和tensor准备，decode完成后直接发起prefill chunk

---

## 小任务（10分钟）
画出有/无Overlap的时间线对比（文字描述）：

```
无Overlap时间线：
|--CPU准备--|--GPU执行--|--CPU处理--|--CPU准备--|--GPU执行--|
                        ^GPU idle^              ^GPU idle^

有Overlap时间线：
|--CPU准备--|--GPU执行--|--GPU执行--|--GPU执行--|
            |--CPU准备--|--CPU准备--|--CPU准备--|
              (overlap)  (overlap)   (overlap)

收益：GPU idle几乎消除，吞吐提升约10-20%（取决于CPU准备时间占比）
```

---

## 自测（5分钟）
**问题1**：Overlap Scheduling的"准备工作"具体包含哪些操作？

> CPU端的准备工作包括：(1)从请求队列取出新请求并tokenize；(2)对tokenized序列做RadixCache的prefix matching（找到可复用的KV长度）；(3)调用BlockManager分配新序列的physical blocks；(4)构建input_ids、position_ids、attn_metadata等tensor并做H2D copy；(5)更新调度状态（移动队列中的请求）。这些操作总耗时通常1-5ms，不overlap则GPU白白等待。

**问题2**：Overlap Scheduling有什么潜在缺点或实现难点？

> (1)内存开销增加——需要维护双份输入buffer；(2)实现复杂度高——需要处理race condition（CPU写buffer时GPU在读另一个buffer）和正确的同步点；(3)调度决策可能次优——准备batch_{i+1}时batch_i还没执行完，不知道是否会释放资源（如序列完成），可能导致保守调度；(4)debug困难——异步执行使得错误难以复现和定位。

---

## 明日预告
明天做一个完整的feature trace：从API到GPU追踪Prefix Caching的完整实现，贯穿Scheduler、BlockManager、ModelRunner、Attention Backend各层

