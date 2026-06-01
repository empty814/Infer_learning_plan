# Week 7 · 周五（7.11）：MLA入门——低维latent压缩KV Cache

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解MLA（Multi-head Latent Attention）通过低维latent空间存储KV Cache的核心原理，能计算其压缩比

---

## 快速回顾（5分钟）

**问题**：GQA中G=4意味着什么？以LLaMA-3-8B（32 Q heads）为例，GQA会将KV heads变成多少个？KV Cache缩小几倍？

> G=4意味着每4个Q head共享1组KV head，32个Q heads对应8个KV heads。KV Cache相比MHA缩小G=4倍（因为KV head数从32减到8）。

---

## 精读材料（25分钟）

- DeepSeek-V2技术报告 Section 3.1：https://arxiv.org/abs/2405.04434
- **只需读**：MLA的架构描述部分（约2-3页），重点看图示和公式
- 重点关注：c_t（latent向量）是什么形状？推理时存储c_t而不是K/V意味着什么？RoPE兼容性问题如何解决？

---

## 核心知识点（15分钟）

- **MLA核心思想**：将K/V信息联合压缩到低维latent向量c中存储，推理时再投影回K和V
  - 压缩：c_t = W_down × h_t（将hidden state压缩到d_latent，如512维）
  - 恢复：K = W_up_K × c_t，V = W_up_V × c_t（推理时即时计算）
- **与标准MHA的对比**：MHA存储K([n_heads × d_head])和V([n_heads × d_head])，总计32768维；MLA只存c（512维），压缩约64倍
- **RoPE兼容性**：RoPE需要作用在K上，但K是从c动态生成的。解决方案：额外缓存小的d_rope维（如64维）的RoPE key部分，与latent拼接存储，总共512+64=576维，仍远小于原始32768维
- **推理额外开销**：多了W_up_K和W_up_V两次矩阵乘法，但矩阵较小，且这部分是compute-bound，对延迟影响有限

---

## 小任务（10分钟）

**手算压缩比**：以DeepSeek-V2为例，MHA的KV Cache per token per layer = 2 × 128 heads × 128 d_head × 2B(FP16) = ____KB。MLA的存储 = (512 + 64) × 2B = ____KB。压缩比是多少？

> 参考答案：MHA = 2 × 128 × 128 × 2 = 65,536 B = 64 KB。MLA = 576 × 2 = 1,152 B ≈ 1.125 KB。压缩比 = 64KB / 1.125KB ≈ 57倍。

---

## 自测（5分钟）

**问题1**：MLA为什么能实现比GQA更高的压缩比？

> GQA只是减少了KV head的数量（从32减到8），但每个head的存储维度不变（head_dim=128）。MLA则将所有head的KV信息联合压缩到远比原始更小的低维向量中（如512维 vs 原始32768维），利用了不同head间KV表示的冗余性，实现了更极致的压缩。

**问题2**：MLA能否从已有的MHA/GQA模型转换得到？为什么？

> 不能直接转换，需要从头训练。因为MLA需要学习W_down和W_up投影矩阵，使得低维latent能够保留足够信息来重建高质量的K和V。这些投影矩阵必须与模型其他参数协同训练。GQA可以从MHA通过mean-pooling+uptrain转换，但MLA的压缩更激进，无法通过简单后处理获得。

---

## 明日预告
周六集中完成本周所有重型动手任务：计算表格、画图、综合分析。
