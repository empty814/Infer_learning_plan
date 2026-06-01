# Week 1 · 周五（5.29）：GPU关键数字 + Roofline概念

> 预计时间：60分钟｜类型：概念记忆 + 直觉建立

## 今日目标
记住三块GPU的核心参数，理解"Decode速度上限 = 带宽 / 模型大小"这个公式，初步了解Roofline模型

---

## 快速回顾（5分钟）
昨天的问题：7B INT4模型 + batch=8 + seq=2048，总显存占用多少？

> 权重3.5GB + KV Cache(1GB×8)8GB = 11.5GB，5070Ti可以跑。

---

## GPU关键数字（必须记住）（15分钟）
参考：https://github.com/ray-project/llm-numbers

| GPU | 显存 | 带宽 | FP16算力 |
|-----|------|------|----------|
| A100 | 80GB | 2 TB/s | 312 TFLOPS |
| H100 | 80GB | 3.35 TB/s | 990 TFLOPS |
| 5070Ti | 16GB | 896 GB/s | 180 TFLOPS |

**核心公式（memory-bound的Decode）：**
```
理论最大Decode速度 = 显存带宽 / 模型大小
```

举例：5070Ti跑7B INT4 → 896GB/s ÷ 3.5GB = **256 tok/s**（理论上限，实测约150-200）

---

## Roofline概念（20分钟）
参考：https://arthurchiao.art/blog/llm-inference-speed-zh/（选读）

**算术强度（Arithmetic Intensity）= FLOPs ÷ Bytes**
- 衡量每搬运1字节数据能做多少次浮点运算
- 单位：FLOP/Byte

**Ridge Point（拐点）= 峰值算力 ÷ 峰值带宽**
- A100：312T ÷ 2T = **156 FLOP/Byte**
- 算术强度 < 156 → memory-bound（性能受带宽限制）
- 算术强度 > 156 → compute-bound（性能受算力限制）

**LLM两阶段在Roofline上的位置：**
- Decode（batch=1）：算术强度 ≈ 1-2，靠左，严重memory-bound
- Prefill（seq=512）：算术强度 ≈ 256-512，靠右，compute-bound

---

## 小任务（15分钟）
计算以下三个数字，加深印象：

1. 5070Ti的Ridge Point是多少 FLOP/Byte？
   > 180T ÷ 896G = **200 FLOP/Byte**

2. 7B FP16模型在A100上Decode的理论速度上限？
   > 2000GB/s ÷ 14GB = **143 tok/s**

3. 如果batch从1增大到32，算术强度如何变化？
   > 从约1变为约32，向Roofline的右边移动，GPU利用率提升

---

## 自测（5分钟）
**问题**：H100比A100在Decode阶段快多少倍？主要靠什么？

> 约1.7倍（3350/14 ÷ 2000/14 = 3.35/2）。主要靠带宽提升（HBM3 3.35TB/s vs HBM2e 2TB/s），而不是算力（算力提升3.2倍但Decode用不满）。

---

## 明日预告
明天（周六）是第一个实操日，3小时：画流程图、填GPU对比表、画Roofline图，把这周的概念全部用图表固化
