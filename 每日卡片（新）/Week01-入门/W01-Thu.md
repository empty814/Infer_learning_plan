# Week 1 · 周四（5.28）：手算显存占用

> 预计时间：60分钟｜类型：概念 + 轻量计算

## 今日目标
掌握两个显存公式，能对任意模型快速估算权重和KV Cache占用

---

## 快速回顾（5分钟）
昨天的问题：为什么Decode是memory-bound？

> 每步Decode需要读取全部模型权重（14GB）但只做极少计算（14G FLOPs），算术强度≈1，远低于GPU的Ridge Point，瓶颈在带宽。

---

## 核心知识点（20分钟）
参考：https://kipp.ly/transformer-inference-arithmetic/（选读，有时间再看）

**两个必须背下来的公式：**

```
权重显存 = 参数量 × 每参数字节数
  FP16 = ×2，INT8 = ×1，INT4 = ×0.5

KV Cache显存 = 2 × n_layers × n_heads × head_dim × seq_len × batch_size × dtype_bytes
             = 2 × n_layers × hidden_dim × seq_len × batch_size × dtype_bytes
```

**LLaMA-2-7B配置（记住这组数字）：**
- 32层，32个注意力头，head_dim=128，hidden_dim=4096

**快速估算：**
- 7B FP16权重 = 7×10⁹ × 2 = **14GB**
- 7B INT4权重 = 7×10⁹ × 0.5 = **3.5GB**

---

## 小任务（25分钟）
用LLaMA-2-7B FP16，计算 **batch=1, seq_len=2048** 时的KV Cache：

```
KV Cache = 2 × 32 × 32 × 128 × 2048 × 1 × 2 bytes = ?
```

自己算完再对答案：
> = 2 × 32 × 4096 × 2048 × 2 = 1,073,741,824 bytes ≈ **1 GB**

所以总显存 = 14GB（权重）+ 1GB（KV Cache）= **15GB**，5070Ti 16GB勉强够（INT4量化后=3.5+1=4.5GB，轻松）

---

## 自测（10分钟）
**问题1**：KV Cache和哪些因素成正比？

> 层数(n_layers)、注意力头数×头维度（=hidden_dim）、序列长度(seq_len)、批次大小(batch_size)。其中seq_len和batch_size是运行时动态增长的主要原因。

**问题2**：5070Ti 16GB能跑7B FP16 + batch=8 + seq=2048吗？

> 不能。KV Cache = 1GB × 8 = 8GB，加上权重14GB = 22GB，超出16GB。INT4量化后 = 3.5 + 8 = 11.5GB，可以跑。

---

## 明日预告
明天记住三块GPU的关键数字，建立性能直觉：Decode速度上限 = 带宽 / 模型大小
