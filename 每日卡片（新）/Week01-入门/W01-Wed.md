# Week 1 · 周三（5.27）：Prefill vs Decode 两阶段

> 预计时间：60分钟｜类型：概念理解

## 今日目标
能清晰解释LLM推理的两阶段区别，说清楚为什么Decode慢、TTFT和TPOT各由谁决定

---

## 快速回顾（5分钟）
昨天的问题：为什么最后一层输出维度等于vocab_size？

> 因为模型需要对词表中每个token给出一个分数（logit），表示"下一个token是它的可能性"。经过softmax后变成概率分布，采样得到下一个token。

---

## 精读材料（20分钟）
- 阅读：https://developer.nvidia.com/blog/mastering-llm-techniques-inference-optimization/
- **只读"Prefill and Decode"相关段落**（搜索关键词定位即可）
- 重点关注：两阶段的计算特性有什么本质不同

---

## 核心知识点（15分钟）

- **Prefill阶段**：一次性并行处理所有prompt tokens → 计算密集（compute-bound）→ 决定TTFT
- **Decode阶段**：每步只产生1个token，需要读取全部模型权重但计算量极少 → 访存密集（memory-bound）→ 决定TPOT
- **TTFT（首token延迟）**：prompt越长，TTFT越大
- **TPOT（每token延迟）**：主要受显存带宽限制，与prompt长度关系不大
- **KV Cache**：Prefill阶段计算的K/V存下来，Decode阶段复用，避免重复计算

关键直觉：Decode每步读14GB权重，只做14G FLOPs的计算——相当于搬运1字节只算1次浮点，极度浪费GPU算力。

---

## 小任务（15分钟）
手算以下两个数字（假设A100，7B模型）：

1. Prefill处理512个token的FLOPs是多少？
   > 约 2 × 7B × 512 = 7.2T FLOPs

2. 单步Decode的理论时间（受带宽限制）是多少ms？
   > 需要读取14GB权重，A100带宽2TB/s → 14GB / 2000GB/s = 7ms/token

---

## 自测（5分钟）
**问题1**：Prefill和Decode哪个是compute-bound？

> Prefill是compute-bound。一次处理大量token，矩阵乘法算术强度高，瓶颈在GPU算力。Decode是memory-bound，每步计算量很小但需要读取全部模型权重。

**问题2**：如果prompt从100变成1000 tokens，TTFT和TPOT哪个变大？

> TTFT明显变大（Prefill计算量增加10倍）。TPOT基本不变（每步Decode权重读取量不变）。

---

## 明日预告
明天学手算显存占用：模型权重和KV Cache各占多少GB，判断你的GPU能否跑得动
