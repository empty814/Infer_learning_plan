# Week 11 · 周四（8.7）：Batch Size对投机解码效果的影响

> 预计时间：60分钟｜类型：分析理解

## 今日目标
从算术强度（arithmetic intensity）的角度，理解为什么投机解码在大batch时收益递减甚至为负

---

## 快速回顾（5分钟）

**问题**：Lookahead Decoding的N-gram cache从哪里获取候选？如果当前生成的是全新内容（与任何已有文本无重叠），Lookahead Decoding会退化成什么？

> N-gram cache从已生成文本和输入prompt中收集。如果生成全新内容，N-gram匹配不到任何候选，verification branch为空，lookahead branch的随机猜测也几乎不会碰巧正确。每步大概率只接受1个token，退化为标准自回归解码，但有多余的N-gram查找和扩大window的额外开销（轻微变慢）。

---

## 精读材料（15分钟）

- 回顾算术强度（Arithmetic Intensity）的概念（参考Roofline model）
- **只需读**：搜索"Roofline Model GPU inference"，阅读一篇简短介绍（约10分钟）
- 重点关注：算术强度如何随batch size变化？什么时候从memory-bound变成compute-bound？

---

## 核心知识点（15分钟）

- **算术强度 = FLOPs / Bytes**：越高越偏向compute-bound（GPU利用率高）；越低越偏向memory-bound（等待数据）
- **Batch=1时的算术强度**：加载7B权重一次做矩阵-向量乘，强度 ≈ 1 FLOP/Byte；A100算力/带宽比 = 312T/2T = 156 FLOP/Byte → 严重memory-bound
- **Batch=N时**：同样加载权重一次，但做N次乘法，强度 ≈ N FLOP/Byte；batch≥156时完全compute-bound
- **投机解码的加速机制**：把N次memory-bound的单token decode合并为1次compute-bound的K-token验证 → batch=1时收益极大
- **大batch时失效**：batch本身已提升算术强度，Decode不再是memory-bound，合并步骤的优势消失；同时Draft模型也需要处理N个请求，Draft开销N倍增大，可能超过收益

---

## 小任务（10分钟）

**手算算术强度**：7B模型（FP16，14GB），一个线性层权重 W(shape: [4096, 4096])，大小 = 4096² × 2B ≈ 32MB。
- Batch=1：计算量 = 2 × 4096² FLOPs，算术强度 = ?
- Batch=32：计算量 = 2 × 4096² × 32 FLOPs，算术强度 = ?
- A100算力/带宽比 = 156 FLOP/Byte，什么batch size时才达到compute-bound？

> 参考答案：Batch=1：算术强度 = 2×4096²/(4096²×2) = 1 FLOP/Byte（严重memory-bound）。Batch=32：算术强度 = 32 FLOP/Byte（仍低于156，仍memory-bound但改善）。达到compute-bound需要batch≥156（超过A100的算力/带宽比）。实际中还需考虑激活值和KV Cache，实际拐点在更小的batch。

---

## 自测（5分钟）

**问题1**：为什么batch=32时投机解码可能反而比不用更慢？

> 原因：(1) Draft模型也需处理32个请求，Draft开销=32×K×draft_cost，不再可忽略；(2) Target验证时输入长度增加K倍（batch×K），验证FLOPs大增；(3) 大batch下Decode本身已接近compute-bound，合并步骤的优势消失；(4) 额外的KV Cache管理开销在大batch时显存压力大。总之：大batch时Decode效率已不低，投机的"合并步骤"优势消失，Draft的额外成本成为净亏损。

**问题2**：实际部署中，如何根据当前负载动态决定是否启用投机解码？

> 策略：通过profiling确定batch阈值B_threshold（如8）。当并发请求数 < B_threshold时启用投机解码（此时memory-bound，收益大）；当并发 ≥ B_threshold时禁用（此时compute-bound，收益小）。更细致的方案：实时监测GPU利用率，利用率低时启用，高时禁用。vLLM等框架正在开发这种自适应策略。

---

## 明日预告
明天做投机解码专题总结，梳理所有方案，给出完整的选型指南。
