# Week 2 · 周四（6.5）：计算理论最大 token/s

> 预计时间：60分钟｜类型：概念理解 + 公式推导

## 今日目标
掌握"理论decode速度 = 带宽 / 模型大小"的公式，能手算不同模型精度下的理论上限，并理解实测偏低的原因。

---

## 快速回顾（5分钟）

**问题**：Tensor Core处理FP8数据的吞吐是FP16的几倍？原因是什么？
> 约2倍。FP8数据宽度是FP16的一半，同样的Tensor Core在一个周期内能处理2倍数量的元素，理论吞吐翻倍。同时FP8模型权重体积也减半，decode阶段从HBM加载时间减半，token/s翻倍。

---

## 精读材料（20分钟）

- 核心公式理解：decode token/s ≈ Memory Bandwidth / Model Size (bytes)
- 背景材料：搜索 "LLM inference roofline model" 阅读任意一篇博客（推荐 "LLM Inference Performance Engineering" by Databricks）
- **只需读 "Memory-bound vs Compute-bound" 和公式推导部分**
- 重点关注：为什么batch=1时模型权重需要每token重新加载一次

---

## 核心知识点（15分钟）

- **核心公式**：decode token/s ≈ 896 GB/s ÷ 模型字节数
- **原理**：batch=1时decode每生成一个token，需完整加载全部权重做向量×矩阵，算术强度≈1 FLOP/Byte，纯memory-bound
- **典型计算结果**：7B FP16(14GB) → ~64 tok/s；7B INT4(3.5GB) → ~256 tok/s；14B INT4(7GB) → ~128 tok/s
- **实测低于理论的原因**：KV Cache额外读写、框架调度开销、量化解码计算开销、实际带宽无法达到峰值
- **加大batch的效果**：每步加载相同权重但处理N个token → 算术强度变为N → 吞吐近似线性增长

---

## 小任务（10分钟）

**手算两个场景**：
1. Qwen2.5-3B FP16模型，参数量3B，FP16每参数2字节，模型大小约6GB，理论decode token/s = ?
2. 如果实测是140 tok/s，带宽利用率 = 实测/理论 = ?

> 参考答案：
> 1. 896 GB/s ÷ 6 GB ≈ 149 tok/s
> 2. 140 / 149 ≈ 94%（带宽利用率较高，说明框架效率不错）

---

## 自测（5分钟）

**问题1**：为什么decode阶段(batch=1)是memory-bound？
> batch=1时每token只产生一个query向量与权重做矩阵乘法，计算量约2×参数量 FLOPs，但需加载全部权重（参数量×精度字节），算术强度≈1 FLOP/Byte，远低于GPU算力/带宽比（约200），瓶颈完全在显存带宽。

**问题2**：batch=8时这个公式还成立吗？
> 近似成立但精度降低。batch=8时算术强度变为约8 FLOP/Byte，仍远低于拐点（约200），仍是memory-bound，但KV Cache读写带宽占比增加，公式会略微高估实际速度。

---

## 明日预告
明天学习GPU性能指标：occupancy、memory throughput、compute throughput，学会用Roofline Model判断kernel瓶颈类型。
