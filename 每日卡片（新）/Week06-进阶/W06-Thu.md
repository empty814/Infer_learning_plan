# Week 6 · 周四（7.3）：StreamingLLM：Attention Sink与无限长度推理

> 预计时间：60分钟｜类型：论文精读

## 今日目标
理解attention sink现象为什么存在，StreamingLLM如何用"4个sink tokens + 滑动窗口"实现固定显存的长序列推理，以及它的局限性。

---

## 快速回顾（5分钟）

**问题**：GQA相比MHA的核心优势是什么？LLaMA-3-8B的G值是多少？节省了多少KV Cache？
> GQA在精度接近MHA的同时，KV Cache缩小G倍，并发能力提升G倍。LLaMA-3-8B使用G=4（Q=32，KV=8），KV Cache是MHA的1/4，节省75%显存，最大并发能力提升4倍。

---

## 精读材料（20分钟）

- StreamingLLM论文：https://arxiv.org/abs/2309.17453
- **只读 Abstract + Section 1（Introduction）和 Section 3（Attention Sink）**，约4页
- 重点关注：attention sink现象的原因，以及StreamingLLM的window+sink设计

---

## 核心知识点（15分钟）

- **Attention Sink现象**：几乎所有LLM中，前几个token（通常前4个）的attention分数总是异常高，与语义无关
- **原因**：softmax要求输出归一化；当没有特别重要的key时，模型学会把"多余"的attention概率分配给固定位置（前几个token）作为"垃圾桶"，这是训练学到的固有模式
- **纯滑动窗口为什么会崩溃**：移除了sink tokens后，softmax归一化出现异常，剩余token被迫承担不属于自己的attention权重，困惑度飙升
- **StreamingLLM设计**：保留前4个sink tokens + 最近N个token的KV Cache；KV Cache大小固定 = (4 + window_size) × per_token_kv
- **局限性**：中间被丢弃的token信息永久丢失，不适合需要长距离依赖（如长文档问答）的任务
- **适用场景**：聊天机器人持续对话、实时语音转写等"流式"场景，只需最近上下文

---

## 小任务（10分钟）

**计算StreamingLLM的显存节省**：LLaMA-3-8B，实际生成了10,000个token，window=1024。

1. Dense Attention（保留全部KV）的KV Cache大小 = ?（MB）
2. StreamingLLM（sink=4 + window=1024）的KV Cache大小 = ?（MB）
3. 节省了多少显存？节省百分比 = ?

> 参考答案：
> 每token KV Cache = 128 KB（基于LLaMA-3-8B参数）
> 1. Dense：10,000 × 128 KB = 1,280 MB ≈ 1.25 GB
> 2. StreamingLLM：(4 + 1024) × 128 KB = 1,028 × 128 KB ≈ 128.5 MB
> 3. 节省：1280 - 128.5 = 1151.5 MB；节省比 = 1151.5/1280 ≈ 90%

---

## 自测（5分钟）

**问题1**：为什么纯滑动窗口（不保留sink tokens）会导致模型推理崩溃？
> softmax要求attention分数归一化总和为1。模型在训练时把"未分配"的attention概率汇聚到前几个固定位置（sink）。如果这些sink被移除，剩余token被迫承担不属于自己的attention权重，导致输出分布严重偏移，困惑度飙升。

**问题2**：StreamingLLM不适合什么任务？原因是什么？
> 不适合需要长距离信息检索的任务，如长文档问答、长文本摘要。因为中间被丢弃的token的KV Cache永久丢失，模型完全无法访问那些信息——相当于"遗忘"了中间所有内容，只能看到最近的window内容。

---

## 明日预告
明天学习H2O（Heavy-Hitter Oracle）：比StreamingLLM更智能的动态token保留策略，通过追踪attention分数决定保留哪些token。
