# Week 9 · 周三（7.23）：MLA vs GQA vs MHA数值对比

> 预计时间：60分钟｜类型：计算分析

## 今日目标
能计算MLA、GQA、MHA各自的KV Cache大小，理解各方案在不同场景下的batch size容量差异

---

## 快速回顾（5分钟）

**问题**：MLA中W_up_K矩阵的形状是什么（以DeepSeek-V2的128 heads, d_head=128, d_latent=512为例）？推理时这次矩阵乘法的FLOPs是多少？

> W_up_K的形状 = (n_heads × d_head, d_latent) = (128×128, 512) = (16384, 512)。推理时对每个token计算K = W_up_K × c_t，FLOPs = 2 × 16384 × 512 ≈ 16M FLOPs（相比attention本身的计算量，这是很小的开销）。

---

## 精读材料（15分钟）

- 回顾DeepSeek-V2论文 Section 3.1的数值部分（KV Cache size comparison table）
- **只需读**：论文中给出的具体数值对比表格，对照自己的计算
- 重点关注：为什么DeepSeek-V2选择MLA而非简单增加GQA的group数？

---

## 核心知识点（15分钟）

- **KV Cache per token per layer (FP16, 2B/dim)**：
  - MHA（128 KV heads）：2 × 128 × 128 × 2B = 64KB
  - GQA（8 KV heads）：2 × 8 × 128 × 2B = 4KB（16x压缩 vs MHA）
  - MLA（d_latent=512, d_rope=64）：(512+64) × 2B = 1.125KB（57x压缩 vs MHA，3.6x压缩 vs GQA）
- **模型质量对比**：MHA ≈ MLA（同参数量下，MLA几乎无质量损失）> GQA（GQA是硬压缩，有一定质量损失）
- **推理计算开销**：GQA无额外计算；MLA需要W_up投影（但可融合，开销约3-5%）
- **训练约束**：GQA可以从MHA事后转换（mean-pooling + uptrain）；MLA必须从头训练，不可事后添加

---

## 小任务（10分钟）

**计算不同seq_len下的总KV Cache**（64层，batch=1，FP16）：

| seq_len | MHA总计 | GQA(8 KV heads)总计 | MLA(512+64)总计 |
|---------|---------|---------------------|----------------|
| 1K | 64KB×64×1024 = ____GB | ? | ? |
| 8K | ? | ? | ? |
| 32K | ? | ? | ? |
| 128K | ? | ? | ? |

> 参考答案：
> MHA：1K=4GB, 8K=32GB, 32K=128GB, 128K=512GB
> GQA：1K=256MB, 8K=2GB, 32K=8GB, 128K=32GB
> MLA：1K≈72MB, 8K≈576MB, 32K≈2.3GB, 128K≈9.2GB

---

## 自测（5分钟）

**问题1**：以64层128heads d=128为例，seq=8K时MHA/GQA/MLA的KV Cache分别是多少？batch size如何影响？

> MHA: 32GB（×batch）；GQA(8 KV heads): 2GB（×batch）；MLA: 576MB（×batch）。80GB显存、模型占40GB时：MHA最大batch=1；GQA最大batch=20；MLA最大batch≈69。

**问题2**：为什么DeepSeek-V2选择MLA而非简单地增大GQA的group数（如增加到64组）？

> GQA增加group数会降低模型质量（每组内的Q heads不得不共享完全相同的KV，牺牲了表达多样性）。GQA从32组→64组虽然KV Cache减半，但质量损失明显。MLA通过学习到的低秩投影可以在更极致的压缩下保持质量（因为W_up对不同head有不同的投影行，保留了head间的差异性）。MLA同时获得更高压缩比和更好的模型质量，是对GQA的本质性超越。

---

## 明日预告
明天动手实操FlashInfer的decode attention API，体验工业级attention kernel库的使用方式。
