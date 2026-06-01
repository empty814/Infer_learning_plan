# Week 4 · 周一（6.16）：量化基础概念

> 预计时间：60分钟｜类型：概念理解

## 今日目标
能写出对称量化和非对称量化的数学公式，理解三种量化粒度（per-tensor / per-channel / per-group）的精度与开销权衡。

---

## 快速回顾（5分钟）

**问题**：量化属于三层优化框架中的哪一层？它主要解决哪种推理瓶颈？
> 模型层面。量化通过降低权重精度减小模型体积，对memory-bound的decode阶段（带宽瓶颈）效果最直接——INT4将权重体积缩小4倍，decode token/s提升接近4倍。

---

## 精读材料（20分钟）

- Hugging Face Quantization文档：https://huggingface.co/docs/transformers/quantization
- **只读 "What is Quantization?" 和 "Types of Quantization" 两节**
- 重点关注：对称/非对称的区别，以及量化粒度如何影响精度

---

## 核心知识点（15分钟）

- **对称量化**：q = round(x / scale)，scale = max(|x|) / (2^(b-1) - 1)；以0为中心，不需要zero_point；INT4范围[-7, 7]共15个值
- **非对称量化**：q = round(x / scale) + zero_point；scale = (max-min)/(2^b-1)；能更好利用整数范围，但计算多一步
- **per-tensor（最粗）**：整个张量1组参数 → per-channel（C组）→ per-group（C×N/group_size组，最细）
- **精度与开销权衡**：粒度越细精度越高，但额外存储的scale参数越多；group_size=128是实践中的甜蜜点
- **反量化（dequant）**：x_hat = (q - zero_point) × scale，量化误差在此引入

---

## 小任务（10分钟）

**手算per-group overhead**：一个(4096, 4096)的INT4权重矩阵，per-group量化(group_size=128)需要存多少额外scale参数？占权重本身大小的百分比是多少？

> 参考答案：
> - 权重本身：4096 × 4096 × 0.5 Byte = 8 MB
> - scale参数：4096 × (4096/128) × 2 Byte(FP16) = 4096 × 32 × 2 = 262,144 Byte ≈ 0.25 MB × 2 = 0.5 MB（scale + zero_point各一个FP16）
> - overhead = 0.5 / 8 = 6.25%

---

## 自测（5分钟）

**问题1**：对称INT4量化（b=4），如果某个channel的max(|x|)=6.3，scale是多少？
> scale = max(|x|) / (2^(b-1) - 1) = 6.3 / 7 = 0.9。即每个INT4整数格子代表0.9的浮点范围。

**问题2**：为什么per-group量化比per-channel更常用（如GPTQ默认group_size=128）？
> per-channel只区分不同输出通道，但同一通道内不同位置的权重分布也可能差异大。per-group能捕捉更细粒度的局部分布差异，在精度提升和overhead（约6.25%）之间取得最佳平衡。

---

## 明日预告
明天手算一个小矩阵的完整INT4量化流程，亲身体验outlier如何破坏量化精度。
