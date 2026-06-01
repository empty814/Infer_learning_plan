# Week 9 · 周五（7.25）：注意力优化总结——技术演进与选型

> 预计时间：60分钟｜类型：系统梳理

## 今日目标
能清晰描述从标准Attention到FlashInfer的完整技术演进脉络，给出不同场景下的选型建议

---

## 快速回顾（5分钟）

**问题**：FlashInfer支持PagedKVCache，而标准的FlashAttention不原生支持。这对serving系统意味着什么？如果不用PagedKVCache，会有什么问题？

> 不用PagedKVCache时需要为每个请求预分配最大序列长度的连续内存，造成严重内部碎片（利用率约50%）和外部碎片（无法服务比空闲块更大的请求）。FlashInfer的PagedKVCache按page按需分配，利用率提升到95%以上，是高并发serving的必要前提。

---

## 精读材料（20分钟）

- 回顾本周和上周的所有方法（标准Attention、FA v1/v2/v3、Flash Decoding、MLA、FlashInfer）
- **只需读**：每个方法笔记的"今日目标"和"核心知识点"（快速扫描，不需要深读）
- 重点关注：每个方法解决的bottleneck是什么？适用于prefill还是decode阶段？

---

## 核心知识点（15分钟）

- **技术演进脉络**：
  ```
  标准Attention (IO-bound, O(N²) HBM访问)
       ↓ 解决IO瓶颈
  FA v1 (Tiling+Online Softmax, O(N²d²/M) IO, ~7x IO减少)
       ↓ 提高计算利用率
  FA v2 (循环重排+减少non-matmul+warp优化, 2x faster, 利用率50-73%)
       ↓ 利用H100新硬件
  FA v3 (Warp Specialization+Pipelining+FP8, 接近硬件上限)
       ↓ 解决decode并行度
  Flash Decoding (split-K沿seq维度, decode专用)
       ↓ 架构级压缩
  MLA (低秩latent, 57x KV Cache压缩)
       ↓ 系统集成
  FlashInfer (PagedKV+BatchDecode+多种layout, serving生产可用)
  ```
- **各方案适用阶段**：Prefill/训练：FA v1/v2/v3；Decode推理：Flash Decoding + FlashInfer；架构设计（训练时）：MLA/GQA
- **选型速查表**：

| 问题 | 方案 | 效果 |
|------|------|------|
| Prefill慢/OOM（长序列） | FlashAttention v2+ | IO降低，内存从O(N²)→O(N) |
| Decode延迟高（长KV） | Flash Decoding | 并行度提升k_splits倍 |
| KV Cache太大 | MLA/GQA（训练时）或量化（推理时） | 内存压缩10-60x |
| Serving吞吐低/内存碎片 | FlashInfer+PagedKV | 利用率95%+，支持动态batch |

---

## 小任务（10分钟）

**场景判断**：以下哪种方案最合适？
1. 训练一个32K长文本理解模型，attention OOM
2. 部署一个在线聊天机器人，decode延迟高（平均生成512 token，KV=4K）
3. 设计一个新的超大模型，需要最小化推理时KV Cache
4. 搭建高并发LLM API服务，内存利用率低

> 参考答案：
> 1. FlashAttention v2（减少prefill的N²IO）
> 2. Flash Decoding（提升decode并行度）
> 3. MLA架构（训练时内置，从架构层面57x压缩）
> 4. FlashInfer + PagedKVCache（减少碎片，提高并发）

---

## 自测（5分钟）

**问题1**：FlashAttention和Flash Decoding分别优化什么阶段？为什么不能用一个方案解决？

> FlashAttention优化Prefill阶段（Q有N个token），瓶颈是N×N矩阵的HBM IO。Flash Decoding优化Decode阶段（Q只有1个token），瓶颈是并行度不足（FA在Q=1时外循环只1次）。两者的bottleneck本质不同——一个是IO量太大，一个是并行度太低，需要不同方案。

**问题2**：MLA和FlashAttention是什么关系？可以同时使用吗？

> 它们是正交的优化：MLA是模型架构层面的改变（压缩KV Cache的存储量），FlashAttention是计算kernel层面的改变（优化attention计算的IO模式）。完全可以同时使用——MLA模型在计算attention时仍然可以用FlashAttention/FlashInfer kernel来执行实际的矩阵运算。

---

## 明日预告
周六集中完成本周所有重型任务：FlashInfer代码实操、思维导图、技术演进图精绘。
