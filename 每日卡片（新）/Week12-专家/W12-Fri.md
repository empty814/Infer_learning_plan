# Week 12 · 周五（8.15）：Chunked Prefill - Stall问题与原理

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：vLLM默认用recompute而非swap的原因是什么？**

> PCIe带宽有限（16-64 GB/s），大量KV Cache搬运会成为瓶颈，且阻塞GPU计算。短序列时重新prefill的代价低于搬运代价，所以默认用recompute更合理。

---

## 精读材料（20分钟）
- 论文：*Sarathi: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills* (Agrawal et al., 2024)
- 参考：https://arxiv.org/abs/2308.16369
- **只读 Abstract + Section 1 (Introduction) + Section 3 (Motivation)**，重点理解stall问题的本质和chunked prefill的基本原理

---

## 核心知识点（15分钟）

- **Stall问题本质**：prefill是compute-bound操作，处理长序列时独占GPU数十到数百毫秒，decode请求被饿死
- **TPOT尖峰**：正常decode每个token约10-30ms，但遇到长prefill时可能飙到100ms+
- **Chunked Prefill原理**：将N tokens的prefill拆成 ceil(N/chunk_size) 个chunk，每个chunk处理chunk_size个tokens
- **Piggyback机制**：在处理一个prefill chunk的同一个iteration中，顺带处理一些decode请求
- **效果**：TPOT从"平稳-突然尖峰-平稳"变成"持续平稳"

---

## 小任务（10分钟）
手算一个简化场景（文字描述时序即可）：

假设：单次forward处理8192 tokens需120ms，处理2048 tokens需35ms，处理1 token(decode)需10ms。

**无chunked prefill**：一个8K prefill请求到达时，5个decode请求的等待时间 = ___

**有chunked prefill（chunk=2048）**：同样场景，decode请求平均等待时间 ≈ ___

> 参考：无chunked：每个decode都要等完整120ms才能执行。有chunked：每个chunk(35ms)后插入decode(10ms)，decode等待时间降至约35ms，P99 TPOT从120ms→35ms。

---

## 自测（5分钟）
**问题1**：为什么长prefill会导致decode请求的TPOT产生尖峰？

> 没有chunked prefill时，一个长prefill（如8K tokens）需要独占GPU 100ms+。在这段时间内，所有decode请求都无法执行forward pass生成下一个token，TPOT从正常的~10-30ms突然飙升到100ms+。

**问题2**：Sarathi论文中的"piggyback"是什么意思？

> 在处理prefill chunk的同一个iteration中，顺便处理一些decode请求。因为prefill chunk让GPU处于compute-bound状态，额外加几个decode token几乎不增加该iteration的耗时，相当于decode请求"搭了prefill的便车"。

---

## 明日预告
周六实操：画出两种batching方案的时序图，计算各种场景下的性能指标，并实验chunked prefill对TPOT稳定性的改善
