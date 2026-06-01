# Week 12 · 周日（8.17）：综合思考 + Week 12 总结

> 预计时间：180分钟｜类型：深度思考 + 综合总结
> 建议节奏：第一小时深度阅读补充 → 第二小时综合思考 → 第三小时Week总结

## 今日目标
深化对调度系统演进逻辑的理解，完成本周综合思考题，写出结构化总结

---

## 第一小时：Chunked Prefill深度阅读（60分钟）

### 补充学习
阅读以下内容之一（选最感兴趣的）：
1. Sarathi论文 Section 4（Chunk Size选择的理论分析）
2. vLLM官方博客关于Chunked Prefill的文章
3. 在vLLM源码中找到 `--enable-chunked-prefill` 参数的处理逻辑

**阅读重点**：
- chunk_size的大小如何影响TTFT和P99 TPOT的tradeoff
- 在高并发decode + 低并发decode两种场景下，推荐的chunk_size分别是多少
- vLLM中`--max-num-batched-tokens`和`--enable-chunked-prefill`的关系

**记录要点**（写在下面空白处或纸上）：

---

## 第二小时：综合思考题（60分钟）

请花30分钟认真思考并写下自己的答案（没有标准答案，写出你的理解）：

**思考题1**：Continuous Batching、Chunked Prefill、Preemption三个技术之间有什么关系？它们是互补的还是有冲突的？

> 参考思路：CB是基础框架，允许动态加入/移除请求；Chunked Prefill在CB基础上进一步解决了长prefill阻塞decode的问题；Preemption是CB在显存不足时的保障机制。三者互补而非冲突——一个完整的serving系统需要同时使用三者。

**思考题2**：如果你有两种用户群体——A类用户发送长prompt（8K tokens）但对TTFT要求不高（<5秒），B类用户发送短prompt（100 tokens）但对TPOT要求严苛（<20ms）——如何配置vLLM参数来同时服务好这两类用户？

> 参考思路：开启chunked prefill（保护B类用户的TPOT），将chunk_size设得较大（如2048-4096，减少A类用户的TTFT增加），可以考虑priority-based scheduling优先保证B类用户的decode slot。

**思考题3**：Iteration-level scheduling解决了Static Batching的问题，但是否引入了新问题？能想到哪些潜在的缺点？

> 参考思路：(1)调度开销——每个iteration都要重新做调度决策，CPU开销增加；(2)显存碎片——动态加入/移除请求导致KV Cache blocks不连续（这也是PagedAttention要解决的问题）；(3)公平性——短请求可能因为GPU资源被长请求占用而饥饿。

---

## 第三小时：Week 12 总结（60分钟）

**完成下面的填空，这是本周学习质量的真实检验：**

```
Week 12 核心知识地图：

1. Static Batching的问题：
   - 根本原因：_______________
   - 量化指标：4个请求(10/20/50/100 tokens)的GPU利用率 = ___

2. Continuous Batching的核心改变：
   - 调度粒度从___变为___
   - 吞吐提升范围：___
   - 对单请求延迟的影响：___

3. vLLM Scheduler三队列：
   waiting：___
   running：___
   swapped：___
   优先级顺序：___

4. Preemption两种策略：
   swap：___（适合___场景）
   recompute：___（适合___场景）
   默认选___的原因：___

5. Chunked Prefill：
   解决问题：___
   核心方法：将___拆成___个chunk
   主要代价：___增大
   vLLM参数：___

本周最大收获：_______________

还没搞清楚的地方：_______________
```

---

## 下周预告
Week 13 进入Prefix Caching专题：SGLang的RadixAttention如何用Radix Tree管理KV Cache前缀复用，以及Disaggregated Inference为什么要把Prefill和Decode分离部署
