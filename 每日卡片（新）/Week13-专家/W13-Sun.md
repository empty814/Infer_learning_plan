# Week 13 · 周日（8.24）：综合思考 + Week 13 总结

> 预计时间：180分钟｜类型：深度思考 + 综合总结
> 建议节奏：第一小时闭卷自测 → 第二小时综合思考 → 第三小时Week总结

## 今日目标
通过闭卷回顾验证调度模块的掌握程度，完成综合思考题，准备进入分布式推理阶段

---

## 第一小时：闭卷自测（60分钟）

**先不看任何笔记，用30分钟回答以下问题，然后对照笔记验证：**

**Q1**：Continuous batching相比static batching的核心改变是什么？能带来多少吞吐提升？

**Q2**：Chunked prefill解决什么问题？chunk size选择有什么tradeoff？

**Q3**：RadixAttention用什么数据结构管理KV Cache？比固定prefix caching好在哪？

**Q4**：为什么要做Prefill-Decode分离？Mooncake和DistServe的区别是什么？

**Q5**：vLLM scheduler的三个队列是什么？preemption的两种策略各适用什么场景？

对照笔记验证后，标记回答中的错误和遗漏。

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：如果面试官问"请介绍LLM serving系统的调度优化技术"，你如何用2分钟回答？

请先自己写出完整的回答框架（不看答案），再对照参考：

> 参考回答框架：LLM serving调度经历了几代演进。第一代Static Batching有严重的padding浪费，Orca提出Continuous Batching将调度粒度细化到每个decode iteration，提升吞吐2-5x。但长prefill会阻塞decode造成延迟尖峰，Sarathi的Chunked Prefill将prefill拆成小块穿插decode解决。SGLang的RadixAttention用radix tree管理KV Cache实现任意前缀复用。最新趋势是Disaggregated Inference——Prefill是compute-bound、Decode是memory-bound，分离部署到不同硬件各自发挥优势，如DistServe做点对点分离、Mooncake做中心化KV存储。

**思考题2**（20分钟）：这两周学的技术中，哪些已经在生产系统中广泛使用？哪些还在研究阶段？

> 广泛使用：Continuous Batching（vLLM/TGI/SGLang都支持）、Prefix Caching（vLLM和SGLang都已实现）、Chunked Prefill（vLLM已支持--enable-chunked-prefill）。研究/早期应用：Disaggregated Inference——DistServe/Splitwise/Mooncake的论文都是2024年发表，目前主要在大公司内部部署，开源框架尚未完全支持。

**思考题3**（20分钟）：从调度技术的演进脉络来看，你预测2025年会出现什么新的优化方向？

（自由思考，无参考答案）

---

## 第三小时：Week 13 总结（60分钟）

**完成下面的填空：**

```
Week 13 核心知识地图：

1. RadixAttention核心数据结构：
   数据结构类型：___
   每个节点存储：___
   新请求匹配过程：___
   LRU淘汰条件：___

2. 多轮对话cache效果：
   第1轮命中率：___
   第10轮命中率：___（假设每轮100+200 tokens）
   随轮次增加，命中率趋势：___

3. Disaggregated Inference：
   Prefill的计算特征：___bound
   Decode的计算特征：___bound
   分离部署的主要代价：___

4. Mooncake vs DistServe的区别：
   DistServe：___
   Mooncake：___

5. 调度技术演进总结（填入解决的问题）：
   Static Batching → CB：解决___
   CB → Chunked Prefill：解决___
   Prefix Caching：解决___
   Disaggregated：解决___

本周最大收获：_______________

还没搞清楚的地方：_______________
```

---

## 下周预告
Week 14 进入分布式推理专题：Tensor Parallelism如何将矩阵运算拆分到多张GPU上，all-reduce通信量如何计算
