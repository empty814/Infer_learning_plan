# Week 7 · 周一（7.7）：KV Cache量化——KIVI与SnapKV

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解KV Cache的两种压缩方向：KIVI的量化策略和SnapKV的选择性保留策略，以及两者可以正交叠加

---

## 快速回顾（5分钟）

**问题**：KV Cache的大小公式是什么？LLaMA-3-8B（32层, 8 KV heads, head_dim=128）在seq=2048、batch=1时KV Cache多大？

> KV Cache = 2 × num_layers × num_kv_heads × head_dim × seq_len × batch × dtype_bytes。代入：2 × 32 × 8 × 128 × 2048 × 1 × 2B = 268,435,456 B ≈ 256 MB。

---

## 精读材料（20分钟）

- KIVI论文：KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (2024)
- SnapKV论文：SnapKV: LLM Knows What You are Looking for Before Generation (2024)
- **只需读**：KIVI的Abstract + Section 3（量化策略设计），SnapKV的Abstract + Section 3.1（attention-based selection）
- 重点关注：为什么Key和Value采用不同的量化轴？SnapKV的selection发生在什么时间点？

---

## 核心知识点（15分钟）

- **KIVI的非对称量化**：Key的outlier集中在某些固定channel维度上（per-channel量化），Value的outlier分散在token维度上（per-token量化），两者分布特性不同故策略不同
- **KIVI压缩效果**：INT4几乎无损，INT2有轻微精度损失但KV Cache缩小8倍（相对FP16）
- **SnapKV的核心观察**：prefill结束时最后N个token的attention pattern，已经能预测生成阶段哪些KV会被高度关注
- **SnapKV的一次性selection**：prefill结束后只做一次token筛选，生成阶段保留selected KV + 最近滑动窗口，零额外开销
- **两者正交可叠加**：先用SnapKV减少保留的token数，再用KIVI量化每个被保留token的KV

---

## 小任务（10分钟）

**手算KIVI压缩比**：LLaMA-3-8B的FP16 KV Cache per token = 2 × 32 × 8 × 128 × 2B = 131,072 B ≈ 128 KB。分别算出INT4和INT2下每token的KV Cache大小及压缩比。

> 参考答案：INT4 = 128KB × (4/16) = 32 KB（4倍压缩）；INT2 = 128KB × (2/16) = 16 KB（8倍压缩）。

---

## 自测（5分钟）

**问题1**：为什么KIVI对Key和Value采用不同的量化策略？

> 因为Key和Value的数值分布特性不同。Key的outlier集中在某些固定的channel维度，per-channel量化能给这些channel分配更大的scale来保护outlier。Value的outlier分散在不同token上，per-token量化能针对每个token的分布范围做精细映射。

**问题2**：SnapKV为什么只在prefill结束后做一次selection，而不在生成过程中持续调整？

> 因为实验验证了prefill末尾token的attention pattern与生成阶段的attention分布具有高度一致性。一次性selection的好处是零额外开销——生成阶段不需要任何attention score统计或eviction逻辑，decode速度不受任何影响。

---

## 明日预告
明天学习Prefix Caching的理论与收益计算，理解为什么相同的system prompt只需要计算一次KV。
