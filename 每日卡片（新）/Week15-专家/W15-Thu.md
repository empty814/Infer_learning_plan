# Week 15 · 周四（9.4）：DeepSeek-V3部署架构分析

> 预计时间：60分钟｜类型：案例分析

## 快速回顾（5分钟）
**Q：全GPU推理和50%层offload的速度差异来自什么？**

> offload时每个token生成需要将每层权重从CPU传到GPU（PCIe~25GB/s），14B模型每层约400MB，20层offload = 每token额外320ms延迟，仅约3 tok/s。全GPU时瓶颈变为HBM带宽（2TB/s），速度高出10-30倍。

---

## 精读材料（25分钟）
- DeepSeek-V3技术报告：https://arxiv.org/abs/2412.19437
- **只读 Abstract + Section 2 (Architecture Overview) + Section 4 (Efficient Inference)**
- 重点关注：671B总参数/37B活跃参数的意义、EP+TP混合部署、Prefill-Decode分离集群、MLA的KV压缩

---

## 核心知识点（15分钟）

- **DeepSeek-V3规模**：671B总参数，37B活跃参数(每token路由到top-8 expert)，256个routed expert + 1个shared expert
- **并行策略组合**：Attention部分用TP（需要频繁通信），MoE部分用EP（expert分散到多卡）
- **Prefill-Decode分离**：prefill(compute-bound)和decode(memory-bound)用不同集群，各自优化
- **MLA（Multi-head Latent Attention）**：KV压缩到低维latent向量，大幅减少decode时的KV Cache显存和带宽
- **推理效率**：虽然671B参数，但每token只激活37B参数，计算量接近37B Dense模型

---

## 小任务（10分钟）
计算DeepSeek-V3的最低部署资源需求：

- 总参数671B，FP8格式（1B/参数）：至少需要 ___ GB存储权重
- 一张H100有80GB，仅存储权重至少需要 ___ 张H100
- 实际部署（加上KV cache和激活）大约需要更多

> 参考：FP8权重 = 671 × 10^9 × 1B = 671 GB，至少需要 ceil(671/80) = 9 张H100只存权重，实际部署一般需要16-32张。

---

## 自测（5分钟）
**问题1**：为什么DeepSeek-V3虽有671B参数但推理速度可以接近37B Dense模型？

> 因为MoE架构下每个token只激活37B参数（top-8 expert + shared expert + attention），计算量与37B Dense模型相当。大量expert参数"休眠"在各卡上不参与当前token的计算。MoE的推理FLOPs远小于同参数量的Dense模型。

**问题2**：MLA是如何减少KV cache的？

> MLA将传统的多头KV cache压缩为一个低维的latent向量。传统MHA每层需要存num_heads×head_dim×2（K和V）×seq_len的cache。MLA将KV投影到低维空间（如512维），只存这个latent，推理时再投影回高维。KV cache大小从O(num_heads×head_dim)降为O(latent_dim)，压缩比可达数倍。

---

## 明日预告
明天做分布式推理总结，画出并行策略选型的完整决策树
