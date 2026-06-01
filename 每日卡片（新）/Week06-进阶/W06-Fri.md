# Week 6 · 周五（7.4）：H2O：动态KV Cache淘汰策略

> 预计时间：60分钟｜类型：论文精读 + 对比分析

## 今日目标
理解H2O的Heavy Hitter动态淘汰机制，能对比StreamingLLM和H2O的适用场景差异，建立KV Cache优化技术的完整视图。

---

## 快速回顾（5分钟）

**问题**：StreamingLLM保留的两种token分别是什么？在什么场景下效果好，什么场景下不适用？
> 保留前4个attention sink tokens + 最近window个token。适合流式对话/语音转写等只需最近上下文的场景；不适合长文档问答等需要随机访问文档中间信息的任务。

---

## 精读材料（20分钟）

- H2O论文：https://arxiv.org/abs/2306.14048
- **只读 Abstract + Section 3（H2O Algorithm）**，约4页
- 重点关注：Heavy Hitter的定义、累积attention score的计算方式、eviction决策

---

## 核心知识点（15分钟）

- **Heavy Hitter定义**：在多层多头attention中，累积获得最高attention权重总和的token
- **累积方式**：每次attention计算后，将每个token作为key获得的attention权重累加到历史分数；分数最高的token就是Heavy Hitter
- **Eviction策略**：维护固定大小的KV Budget；新token加入时预算满则驱逐累积分数最低的token
- **动态变化**：保留的token集合随生成过程变化，而不是固定的前4个
- **优势**：文档中真正重要的关键信息（高频被关注的token）能被保留，长文本任务准确率更高
- **代价**：每步生成需要更新attention score统计 + 执行eviction决策，增加计算开销和实现复杂度

**StreamingLLM vs H2O 对比**：

| 维度 | StreamingLLM | H2O |
|------|-------------|-----|
| 保留策略 | 固定：前4个sink + 最近N个 | 动态：top-k attention score + 最近N个 |
| 计算额外开销 | 极低（无统计维护） | 低（累积分数更新+排序） |
| 长文本任务 | 差（中间信息丢失） | 好（重要token被保留） |
| 实现复杂度 | 简单 | 中等 |
| 适合场景 | 流式对话，只需近期上下文 | 长文档问答，需要保留关键信息 |

---

## 小任务（10分钟）

**模拟H2O eviction过程**：

KV Budget = 5，当前缓冲中保留的token及其累积attention分数：
- Token A: score=3.2
- Token B: score=1.5
- Token C: score=4.1
- Token D: score=0.8
- Token E: score=2.0

新token F到来，需要eviction。请问：
1. 哪个token应该被驱逐？
2. 驱逐后保留的集合是什么？
3. 如果F的attention分数是0.3，再来token G，哪个token会被驱逐？

> 参考答案：
> 1. 驱逐Token D（score=0.8，最低）
> 2. 保留：A(3.2), B(1.5), C(4.1), E(2.0), F(0.3)
> 3. Token F的score最低（0.3），G到来时驱逐F；保留：A, B, C, E, G

---

## 自测（5分钟）

**问题1**：H2O相比StreamingLLM最大的优势体现在什么场景？
> 长文本中信息分布不均匀的场景：如长文档问答（答案在文档中间某个特定位置），关键实体/论点被高频关注（高attention score）会被H2O保留；而StreamingLLM只保留最近上下文，会完全丢失这些中间信息。

**问题2**：KV Cache优化技术可以分为哪几类？各举一个代表技术。
> (1) 架构层面减少KV heads数量：GQA（LLaMA-3-8B，G=4）；(2) 显存管理/消除碎片：PagedAttention（vLLM）；(3) 精度压缩：FP8 KV Cache（vLLM --kv-cache-dtype fp8）；(4) KV丢弃/稀疏化：StreamingLLM（sink+window）、H2O（动态eviction）。多种技术可以组合使用。

---

## 明日预告
明天（周六）集中完成本周所有重型实操：KV Cache计算练习、Block Table手绘、vLLM source code阅读、GQA注意力图绘制、StreamingLLM效果验证。
