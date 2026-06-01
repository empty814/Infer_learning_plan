# Week 3 · 周一（6.9）：推理优化技术全景

> 预计时间：60分钟｜类型：综述阅读

## 今日目标
能画出LLM推理加速技术的三层分类框架，理解每个层面解决的核心问题。

---

## 快速回顾（5分钟）

**问题**：Decode阶段是memory-bound还是compute-bound？Prefill阶段呢？各自的优化方向是什么？
> Decode(batch=1)是memory-bound，瓶颈在显存带宽，优化方向是减小模型体积（量化）和提高算术强度（增大batch）。Prefill是compute-bound，瓶颈在算力，优化方向是算子融合和降精度。

---

## 精读材料（25分钟）

- 论文：arxiv 2404.14294 "A Survey on Efficient Inference for LLMs"
  https://arxiv.org/abs/2404.14294
- **只读 Introduction（约2页）和 Section 2 分类框架（约3页）**，不需要读具体技术细节
- 重点关注：三个优化层面是如何划分的，每个技术类别解决什么核心问题

---

## 核心知识点（15分钟）

- **模型层面**：量化（Quantization）、知识蒸馏（Distillation）、剪枝（Pruning）、结构优化（MoE/SSM）——改变模型本身
- **系统层面**：批处理（Batching）、KV Cache管理、Flash Attention、投机解码（Speculative Decoding）——改变计算组织方式
- **硬件层面**：算子融合（Kernel Fusion）、专用芯片设计——改变底层执行
- **三层可以叠加**：实际部署往往同时使用量化（模型层）+ Continuous Batching（系统层）+ 算子融合（硬件层）
- **推理瓶颈本质**：decode memory-bound + prefill compute-bound，所有优化都是针对这两个瓶颈

---

## 小任务（10分钟）

**快速分类练习**：以下5个技术，分别属于哪个层面（模型/系统/硬件）？解决哪种瓶颈（带宽/算力/延迟）？

1. INT4量化
2. PagedAttention
3. Flash Attention
4. 投机解码（Speculative Decoding）
5. 知识蒸馏

> 参考答案：
> 1. INT4量化：模型层，主要解决带宽瓶颈（减小权重体积）
> 2. PagedAttention：系统层，解决显存碎片（提高KV Cache利用率）
> 3. Flash Attention：系统层（也可算算子/硬件层），解决带宽瓶颈（减少HBM访问）
> 4. 投机解码：系统层，解决decode延迟（多token并行验证）
> 5. 知识蒸馏：模型层，同时减少参数量和计算量

---

## 自测（5分钟）

**问题1**：量化属于哪个层面？Flash Attention属于哪个层面？
> 量化属于模型层面，通过降低权重精度减小模型体积和计算量。Flash Attention属于系统层面（IO感知的注意力优化），通过重新组织访存模式减少HBM读写次数，不改变模型结构。

**问题2**：投机解码解决的是什么瓶颈？核心思想是什么？
> 解决decode阶段逐token串行生成导致的延迟瓶颈。核心思想：用小模型快速猜测多个token，大模型一次并行验证，将多次串行decode变为一次并行verify，在不损失质量的前提下提高生成速度。

---

## 明日预告
明天深入模型层面优化：量化、蒸馏、剪枝、MoE的核心思想和工程权衡。
