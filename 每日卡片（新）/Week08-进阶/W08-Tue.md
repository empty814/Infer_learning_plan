# Week 8 · 周二（7.15）：FlashAttention Tiling策略

> 预计时间：60分钟｜类型：概念理解

## 今日目标
能描述FlashAttention的分block计算策略，理解为什么tiling能避免将N×N矩阵写入HBM，以及block size如何确定

---

## 快速回顾（5分钟）

**问题**：seq_len=8192, num_heads=32, FP16下，标准attention的S矩阵总共占多少HBM？与A100的SRAM相比如何？

> 32 × 8192 × 8192 × 2B = 4GB。而A100的SRAM约20MB（共享于108个SM），32 head的S矩阵比SRAM大200倍，必须写入HBM，这是IO瓶颈的根源。

---

## 精读材料（25分钟）

- FlashAttention论文 Section 3.1-3.2，Algorithm 1：https://arxiv.org/abs/2205.14135
- **只需读**：Algorithm 1伪代码 + Section 3.1的文字描述
- 重点关注：外循环和内循环分别遍历什么？每次加载到SRAM的是哪些数据？为什么能保证不把N×N矩阵写回HBM？

---

## 核心知识点（15分钟）

- **Tiling策略**：Q分成Br行的block，K/V分成Bc列的block；外循环遍历K/V blocks（N/Bc次），内循环遍历Q blocks（N/Br次）
- **SRAM内计算**：每次只加载一个Q block(Br×d)和一个KV block(Bc×d)到SRAM，在SRAM内完成局部S=QK^T(Br×Bc) → 局部softmax → 乘V(Bc×d) → 得到局部输出(Br×d)，不把局部S写回HBM
- **关键约束**：SRAM需能容纳：Q block + KV block + 局部S + 局部输出，即 Br×d + 2×Bc×d + Br×Bc ≤ M（SRAM大小）
- **Online Softmax的必要性**：分块后每次只看到部分K，不知道全局max和sum，需要online方式维护running statistics（详见明天）
- **反向传播代价**：不存S和P的代价是反向传播需要重计算它们，但IO节省远大于重计算开销

---

## 小任务（10分钟）

**计算block size**：设M=192KB（每个SM的SRAM大小），d=128，FP16。根据公式Bc = M/(4d) 和 Br = min(Bc, d)，计算Bc和Br，并验证局部S矩阵（Br×Bc）+ Q block + KV block能否放进192KB SRAM。

> 参考答案：Bc = 192×1024 / (4×128×2) = 196,608 / 1,024 = 192（tokens）；Br = min(192, 128) = 128。局部S = 128×192×2 = 48KB；Q block = 128×128×2 = 32KB；KV blocks = 192×128×2×2 = 96KB；总计 = 176KB < 192KB，可以放下。

---

## 自测（5分钟）

**问题1**：FlashAttention的外循环为什么遍历K/V，内循环遍历Q（v1版本）？

> 因为每个Q block需要看到所有K/V才能得到最终输出。外循环K/V时，每个Q block的输出在内循环过程中逐步累积更新。一个K/V block加载一次就被所有Q blocks使用，减少K/V的重复加载次数。

**问题2**：反向传播时为什么需要重计算？这样不会更慢吗？

> 因为前向时没有把S和P存到HBM，反向传播需要它们来计算梯度，所以要从Q/K/V重新算一遍（recomputation）。虽然增加了FLOPs，但省去了O(N²)的HBM读写。由于attention是IO-bound，减少IO带来的加速远超重计算的开销，整体仍然更快且省内存。

---

## 明日预告
明天深入推导Online Softmax——FlashAttention能在分块计算中维护正确softmax的数学基础。
