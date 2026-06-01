# Week 6 · 周二（7.1）：PagedAttention：分页管理KV Cache

> 预计时间：60分钟｜类型：论文精读

## 今日目标
能画出PagedAttention的Block Table示意图，解释prefix sharing与copy-on-write机制如何实现KV Cache的高效共享。

---

## 快速回顾（5分钟）

**问题**：LLaMA-3-8B每生成一个新token，KV Cache新增多少字节？seq=8192、batch=1时总KV Cache是多少？
> 单token新增 = 2×32×8×128×2 = 131,072 Byte = 128 KB。seq=8192、batch=1时总KV Cache = 8192×128 KB = 1 GB。

---

## 精读材料（25分钟）

- PagedAttention论文：https://arxiv.org/abs/2309.06180（vLLM论文）
- **只读 Section 2（Background）和 Section 3（PagedAttention）**，重点是显存碎片问题的分析和Block Table的设计
- 重点关注：为什么传统方式只有50%利用率，Block Table如何解决碎片问题

---

## 核心知识点（15分钟）

- **传统KV Cache问题**：为每个请求预分配max_seq_len的连续显存，内部碎片（实际长度<预分配）+ 外部碎片（碎片空间难以复用），平均显存利用率约50%
- **Block是基本管理单位**：默认block_size=16 tokens；Logical Block（逻辑连续）通过Block Table映射到Physical Block（物理非连续，按需分配）
- **按需分配**：只在新token生成需要时才分配新的Physical Block，不预留，利用率>95%
- **Prefix Sharing**：多个请求共享相同system prompt的Physical Block，引用计数管理
- **Copy-on-Write**：共享Block被某请求修改时，分配新Block并复制，原Block引用计数减1；Beam Search场景下多beam共享前缀，分叉时才复制
- **Prefix Caching（跨批次）**：已计算的KV Blocks缓存下来，后续新请求如有相同prefix可直接命中跳过prefill

---

## 小任务（10分钟）

**计算Prefix Sharing的收益**：一个RAG应用有10个并发请求，每个请求包含相同的2000 token system prompt + 500 token user message。

1. 无Prefix Sharing时，总KV Cache占用（tokens数量）= ?
2. 开启Prefix Sharing后，总KV Cache占用 = ?
3. 显存节省百分比 = ?

> 参考答案：
> 1. 无sharing：10 × (2000 + 500) = 25,000 tokens的KV Cache
> 2. 有sharing：2000（共享一份system prompt）+ 10 × 500 = 7,000 tokens
> 3. 节省比 = (25000 - 7000) / 25000 = 72%；显存节省72%，同时prefill计算量也减少72%（共享部分不需要重算）

---

## 自测（5分钟）

**问题1**：PagedAttention的Physical Block可以非连续存储，为什么不影响attention计算的正确性？
> attention计算对每个token的K/V独立做点积，不要求所有token在物理上连续。通过Block Table找到每个Logical Block对应的Physical Block地址，kernel逐Block加载计算即可。Block内部是连续的，只是不同Block之间可以不连续。

**问题2**：Copy-on-Write在Beam Search中如何工作？最坏情况下需要复制多少Block？
> 多个beam共享已生成前缀的Physical Blocks（ref_count=beam_width）。当某个beam的新token与其他beam不同时，触发COW——分配新Block，复制内容，更新该beam的Block Table。beam_width=4时，最坏情况（4个beam都不同）需要3次COW（原Block留给1个beam，其余3个各复制一份）。

---

## 明日预告
明天学习GQA（Grouped-Query Attention）：从模型架构层面减少KV Cache大小，理解MHA/MQA/GQA的设计权衡。
