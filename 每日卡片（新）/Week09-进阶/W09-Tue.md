# Week 9 · 周二（7.22）：MLA——低秩latent压缩KV Cache（深入）

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解MLA的完整数据流，能画出MLA与标准MHA的对比示意图，并计算实际压缩比

---

## 快速回顾（5分钟）

**问题**：Flash Decoding的split-K策略中，k_splits应该取多大？取太大有什么坏处？

> k_splits应使总并行度（batch×heads×k_splits）略大于GPU SM数量×2（oversubscription以隐藏latency）。取太大的坏处：(1) 每段seq_len太短，每个thread block工作量太少；(2) reduce阶段输入增多，虽然reduce轻量但也有开销；(3) 中间结果占用更多HBM。通常k_splits取8-32。

---

## 精读材料（25分钟）

- DeepSeek-V2论文 Section 3.1：https://arxiv.org/abs/2405.04434
- **只需读**：MLA的完整架构描述部分，包括公式3-8（压缩/恢复投影）和RoPE处理方案
- 重点关注：c_t是如何计算的？K和V是如何从c_t恢复的？d_rope部分为什么需要单独处理？

---

## 核心知识点（15分钟）

- **MLA完整数据流**：
  - 压缩：c_t = W_down × h_t（hidden state降维到d_latent，如5120→512）
  - 缓存：只存c_t（512维 per token per layer），而不是K和V
  - 恢复：K = W_up_K × c_t，V = W_up_V × c_t（推理时即时计算）
- **与MHA的根本区别**：MHA中K/V是独立计算和存储的（信息没有共享），MLA把所有head的KV信息编码到一个低维共享表示中（利用了head间的冗余性）
- **RoPE兼容方案**：K分为two parts——从c_t生成的content key（no-rope）+ 单独缓存的d_rope=64维的position key（with-rope）。总缓存 = d_latent + d_rope = 512+64 = 576维
- **W_up矩阵融合优化**：推理时W_up_K可以被吸收到Q的投影中（W_Q × W_up_K^T），避免显式计算中间K，进一步节省计算

---

## 小任务（10分钟）

**画出MLA数据流对比图**：

标准MHA（每token per layer的存储路径）：
```
h_t → W_K → K_t（直接缓存，128heads×d128 = 16384维）
h_t → W_V → V_t（直接缓存，128heads×d128 = 16384维）
总存储：32768维 × 2B/dim = 64KB
```

MLA（每token per layer的存储路径）：
```
h_t → W_down → c_t（缓存，512维）+ separate RoPE key（缓存，64维）
K_t = W_up_K × c_t（推理时恢复，不存储）
V_t = W_up_V × c_t（推理时恢复，不存储）
总存储：576维 × 2B/dim = 1.125KB
```

> 压缩比 = 64KB / 1.125KB ≈ 57倍。

---

## 自测（5分钟）

**问题1**：MLA为什么能压缩KV Cache？代价是什么？

> MLA观察到KV的信息存在冗余（high-rank representation但low intrinsic dimension），通过learned low-rank projection将其投影到低维latent空间。代价：推理时每步需要额外两次矩阵乘法（W_up_K和W_up_V）将latent恢复为K和V；需要从头训练（不能从MHA转换）。

**问题2**：GQA和MLA都能压缩KV Cache，两者有什么本质区别？

> GQA是"硬压缩"——直接减少KV head数量，同组的Q heads共享完全相同的KV，损失了head间的多样性。MLA是"软压缩"——通过learned投影将所有head的KV编码到共享latent，投影矩阵W_up_K对不同head有不同输出（保留了head间差异），能以更极致的压缩比维持模型质量。

---

## 明日预告
明天进行MLA与GQA/MHA的完整数值对比，计算不同seq_len和batch size下的显存需求。
