# Week 13 · 周五（8.22）：调度系统总结 - 技术演进线

> 预计时间：60分钟｜类型：综合总结

## 快速回顾（5分钟）
**Q：Mooncake面临的最大技术挑战是什么？**

> 网络延迟和带宽。每个decode step需要从远端存储读取KV Cache，即使RDMA也有微秒级延迟。当并发请求多时，聚合带宽需求巨大，要求极高速网络互联（如400Gbps InfiniBand/RDMA）和精心设计的预取策略。

---

## 精读材料（20分钟）
- 回顾本周（D88-D89）内容，特别是调度技术演进脉络
- 阅读 vLLM 官方文档中关于连续批处理的介绍：https://docs.vllm.ai/en/latest/serving/distributed_serving.html
- **重点梳理**：每个技术解决了前一个技术引入的什么问题，以及自身带来的新挑战

---

## 核心知识点（15分钟）
整理完整演进线（每个技术的"问题-方案-代价"三元组）：

- **Static Batching → Continuous Batching**：解决padding浪费，引入更复杂的调度逻辑
- **Continuous Batching → Chunked Prefill**：解决长prefill阻塞decode的stall问题，引入TTFT增大的tradeoff
- **Prefix Caching（RadixAttention）**：解决重复前缀的冗余计算问题，引入显存管理和淘汰策略的复杂度
- **Disaggregated Inference**：解决compute-bound和memory-bound操作混合部署的效率问题，引入网络传输KV Cache的延迟
- **趋势**：调度粒度越来越细，系统越来越分布式，复杂度越来越高

---

## 小任务（10分钟）
回答以下问题（文字，1-2句）：

Prefix Caching和Chunked Prefill是互补还是互斥的技术？为什么？

> 参考答案：互补。Prefix Caching减少需要做的prefill计算量（命中cache的部分无需重算），Chunked Prefill让剩余的prefill计算不阻塞decode。两者可以同时使用：先用prefix cache跳过已有的KV部分，对cache miss的部分用chunked prefill分块处理。

---

## 自测（5分钟）
**问题1**：从Static Batching到Disaggregated Inference，调度粒度发生了什么变化？

> Static Batching以整个batch生命周期为调度单位 → Continuous Batching以每个decode iteration为单位 → Chunked Prefill以token chunk为单位 → Disaggregated Inference将整个推理过程拆成Prefill和Decode两个独立阶段分别调度。每次粒度细化都带来更高的资源利用率，但也增加了系统复杂度。

**问题2**：如果你要设计一个面向2024年的LLM serving系统，你会集成哪些调度技术？

> 最优实践：(1) Continuous Batching作为基础调度框架；(2) Chunked Prefill处理长prompt场景；(3) RadixAttention做prefix caching减少冗余计算；(4) 根据规模决定是否Disaggregate——小规模用混合部署即可，大规模才值得Prefill-Decode分离。

---

## 明日预告
周六深度实操：画技术演进全景图、完成对比表、实验观察vLLM scheduler的实际行为
