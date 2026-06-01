# Week 10 · 周一（7.28）：投机解码核心思想

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解投机解码为什么能实现无损加速，以及它利用了GPU从memory-bound到compute-bound的哪个特性

---

## 快速回顾（5分钟）

**问题**：注意力优化中，FlashAttention主要优化哪个阶段？Flash Decoding主要优化哪个阶段？两者解决的bottleneck有何不同？

> FlashAttention优化Prefill阶段（Q有N个token），瓶颈是N×N矩阵的HBM IO（IO-bound）。Flash Decoding优化Decode阶段（Q只有1个token），瓶颈是并行度不足（只有batch×heads个thread blocks）。前者减少IO量，后者增加并行度，bottleneck本质不同。

---

## 精读材料（20分钟）

- Leviathan et al. 2022 "Fast Inference from Transformers via Speculative Decoding" Abstract + Section 1：https://arxiv.org/abs/2211.17192
- **只需读**：Abstract（2分钟）+ Section 1 Introduction（15分钟）
- 重点关注：为什么说自回归decode是严重memory-bound？"一次前向验证K个token"与"处理K长prompt"在计算上有什么关系？

---

## 核心知识点（15分钟）

- **Decode严重memory-bound**：每步生成1个token，需加载全部模型权重一次；7B模型FP16 = 14GB，A100带宽2TB/s → 加载耗时7ms；实际计算FLOPs只需0.045ms，GPU利用率不到1%
- **Speculative Decoding核心流程**：(1) 小而快的Draft模型先猜K个token（K=4-8）；(2) Target大模型一次前向验证全部K个token（等价于处理K长prompt）；(3) 接受正确的，拒绝第一个错误位置，从修正分布重采样
- **为什么能加速**：大模型处理K个token的时间 ≈ 处理1个token的时间（compute-bound时batch增大不显著增加延迟）；一次验证相当于最多得到K+1个token
- **无损保证**：通过拒绝采样算法，输出分布与直接用Target模型完全一致（数学可证）
- **加速来源**：把多次串行memory-bound的Decode合并成一次类Prefill的并行验证

---

## 小任务（10分钟）

**手算加速收益**：设Target模型单次forward = 100ms，Draft模型单次forward = 10ms，Draft生成K=5个token，平均接受3个token。计算投机解码的加速比（对比直接用Target生成3个token）。

> 参考答案：投机解码总耗时 = Draft 5步×10ms + Target验证1次×100ms = 50ms + 100ms = 150ms，得到3个token。直接Target生成：3×100ms = 300ms。加速比 = 300/150 = 2x。

---

## 自测（5分钟）

**问题1**：投机解码在batch_size=1时加速最明显，batch变大后收益递减，为什么？

> batch=1时Decode严重memory-bound（算术强度极低），投机解码通过并行验证大幅提升利用率收益大。batch变大后，每步的矩阵乘法规模增大，Decode本身的算术强度提升，逐渐接近compute-bound，此时额外引入Draft模型的开销反而可能成为负担。

**问题2**：Draft模型猜错了怎么办？这会影响最终输出质量吗？

> 验证算法在错误位置拒绝并从修正分布重采样，数学上保证了每个位置的边际分布等于Target分布p。所以Draft猜错不会影响输出质量，只会影响加速效果（猜错越多，加速比越低）。

---

## 明日预告
明天推导投机解码的理论加速比公式，理解接受率α如何决定实际加速效果。
