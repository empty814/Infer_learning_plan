# Week 2 · 周日（6.8）：综合思考 + Week 2 总结

> 预计时间：180分钟｜类型：综合总结

## 今日目标
回顾整理本周GPU硬件知识，完成跨Day的综合思考题，填写Week 2总结框架，为下周学习推理框架打好基础。

---

## 第一小时：深度阅读 + 整理笔记（60分钟）

### 补充阅读：GPU硬件与推理效率的整体视角

阅读以下任一篇综述，建立"硬件→瓶颈→优化策略"的完整视角：

- 搜索 "LLM Inference Efficiency Survey" 找一篇近年综述，只读 Introduction 和 Hardware-aware 部分
- 或者回顾 D14 的核心逻辑链，重新画出关系图：
  ```
  GPU硬件层：HBM带宽(896GB/s) → Tensor Core算力 → SM数量(70)
       ↓
  瓶颈层：memory-bound(decode, 算术强度≈1) ↔ compute-bound(prefill)
       ↓
  优化层：量化(减小模型大小) / 加batch(提高算术强度) / Flash Attention(减少HBM访问)
  ```

整理并对比本周产出的三张图（层次结构图、显存金字塔图、Roofline Model草图），确保概念之间能相互印证。

---

## 综合思考（30分钟）

以下三道题跨越本周多张卡，没有唯一答案，写出思考思路即可。

**思考题1**：一个7B FP16模型，batch=1 vs batch=32 vs batch=256，分别处于什么瓶颈区域？每个场景的优化方向有何不同？

> 参考思路：batch=1：算术强度≈1，深度memory-bound，优化方向是减小模型（量化）或合并请求。batch=32：算术强度≈32，仍是memory-bound（拐点~223），但吞吐已提升约32倍，KV Cache开始占用显著带宽。batch=256：算术强度≈256，接近或超过Roofline拐点，正在向compute-bound过渡，此时继续加batch提升有限，应优化算子融合和Tensor Core利用率。实际中16GB显存难以支持256个并发序列的KV Cache。

**思考题2**：Shared Memory的高带宽（21× HBM）在实际kernel中有什么限制？为什么不能无限利用？

> 参考思路：限制主要有三个：(1) 容量限制，每SM只有~128KB，大矩阵无法完整放入，需要tiling分块；(2) Bank conflict，Shared Memory被分成32个bank，多线程同时访问同一bank会序列化，退化为低带宽；(3) Occupancy权衡，使用更多Shared Memory会减少每SM可以驻留的Block数，可能降低延迟隐藏能力。Flash Attention正是精心设计了分块大小来在这三个限制之间取得平衡。

**思考题3**：如果未来HBM带宽提升到4倍（3.5 TB/s），对LLM推理性能影响有多大？哪些场景受益最多，哪些受益有限？

> 参考思路：受益最多：decode阶段（memory-bound），理论token/s提升约4倍；小batch推理（batch=1~16）几乎线性受益。受益有限：prefill阶段（compute-bound，已是算力瓶颈）；大batch推理（算术强度高，带宽不是主要限制）；量化后模型（已通过减小模型大小降低了对带宽的依赖）。

---

## Week 2 总结（30分钟）

填写以下框架（不要只复制笔记，尽量用自己的语言）：

### 核心概念回顾
- GPU并行组织：____（从大到小四个层次，各层的调度/通信特性）
- 显存层次：____（四层，从慢到快，关键带宽数字）
- Tensor Core的本质：____（做什么运算，为何比CUDA Core快）

### 重要数字和公式
- 5070Ti HBM带宽：____ GB/s
- Shared Memory vs HBM带宽比：约 ____×
- Roofline拐点算术强度：约 ____ FLOPs/Byte（FP16 Tensor Core）
- 7B FP16理论decode速度：约 ____ tok/s
- 7B INT4理论decode速度：约 ____ tok/s

### 认知变化
- 学这周之前，我以为LLM推理慢是因为：____
- 学完之后，我理解真正的瓶颈是：____
- 最让我印象深刻的概念是：____，因为____

### 本周疑问记录
1. ____
2. ____
3. ____

---

## 下周预告

Week 3 进入推理框架与优化技术：
- 周一：vLLM的PagedAttention，理解KV Cache高效管理
- 周中：Flash Attention原理，为何比标准Attention快
- 周末：部署vLLM并进行benchmark实测

带着本周的硬件知识，下周的框架优化技术会更容易理解其"为什么有效"。
