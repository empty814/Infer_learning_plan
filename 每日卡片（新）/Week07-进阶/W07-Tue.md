# Week 7 · 周二（7.8）：Prefix Caching原理与收益分析

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解Prefix Caching如何通过hash匹配跳过重复前缀的prefill，能计算其理论TTFT收益

---

## 快速回顾（5分钟）

**问题**：KIVI的INT2量化能把KV Cache压缩8倍，为什么实际部署中通常选INT4而非INT2？

> 因为INT2只有4个离散值，表示能力非常有限，对数值分布范围较大或需要高精度的场景会造成明显的量化误差。实验表明某些复杂推理任务上INT2会导致可观测的精度下降。INT4提供4倍压缩的同时几乎无损，是更安全的选择。

---

## 精读材料（20分钟）

- vLLM文档中的Prefix Caching章节：https://docs.vllm.ai/en/latest/automatic_prefix_caching/apc.html
- **只需读**：概念介绍部分 + 使用方法部分（跳过详细实现细节）
- 重点关注：prefix caching的触发条件是什么？为什么第一个请求没有收益？

---

## 核心知识点（15分钟）

- **Prefix caching的本质**：对已计算的KV Cache blocks做hash存储，后续请求若有相同前缀则直接复用，跳过对应部分的prefill计算
- **第一次无收益**：cache为空时必须完整计算并存储，从第二个相同前缀的请求开始获益
- **Block对齐要求**：vLLM以16个token为一个block做hash，前缀长度必须是16的整数倍才能完整命中
- **理论收益上界**：节省的比例 = 可复用prefix tokens / 总prompt tokens（如system prompt占2000/2100 ≈ 95%）
- **显存trade-off**：cached blocks持续占用physical blocks，减少了可用于新请求KV Cache的空间，需要根据实际场景权衡是否开启

---

## 小任务（10分钟）

**思考题**：一个服务有一个2048 token的固定system prompt，每个用户消息平均约100 token。开启prefix caching后，从第几个请求开始获益？理论上每个获益请求的TTFT能减少多少百分比？

> 参考答案：从第2个请求开始获益。理论TTFT减少比例 = 2048/(2048+100) ≈ 95.3%（跳过了几乎所有prefill计算）。但实际通常只能达到60-80%，因为有cache查找开销和block对齐损失。

---

## 自测（5分钟）

**问题1**：如果10个请求的system prompt只有最后1个字不同（如用户名放末尾），prefix caching还能生效吗？

> 能生效。vLLM按16 token的block做hash，用户名在末尾时前面相同部分的所有blocks仍然可以命中cache。只有包含用户名的那个block（及其之后的blocks）无法命中。建议将变化部分放在prompt末尾以最大化cache命中率。

**问题2**：Prefix caching会占用额外的GPU显存吗？对能同时服务的并发数有何影响？

> 是的，cached blocks占用GPU显存（保留physical blocks不释放）。这会减少可用于新请求KV Cache的free blocks数量，可能导致能同时服务的并发请求数减少。但由于跳过prefill提升了整体吞吐，通常净效果是正的。

---

## 明日预告
明天学习FP8 KV Cache的数据格式与显存收益，理解为什么E4M3适合KV Cache量化。
