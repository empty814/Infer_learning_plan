# Week 17 · 周五（9.19）：算子开发总结 - Workflow与优化方法论

> 预计时间：60分钟｜类型：综合总结

## 快速回顾（5分钟）
**Q：Triton开发中最容易犯的3个错误是什么？**

> (1) 忘记mask导致越界访问——养成习惯对所有load/store加mask；(2) accumulator精度不够导致数值错误——始终用float32做累加；(3) BLOCK_SIZE假设数据对齐但实际不对齐——测试非2的幂次的输入size。避免方法：先确保正确性，再优化性能。

---

## 精读材料（20分钟）
- 回顾本周（D106-D116）所有内容，特别是workflow和优化手段表
- **重点梳理**：整理从需求到最终优化的完整开发流程，以及两类瓶颈对应的两类优化策略

---

## 核心知识点（15分钟）

- **Triton开发workflow**：分析计算pattern → 选并行策略 → 写naive kernel → 验证正确性 → benchmark → profile(NCU) → 找瓶颈 → 优化 → autotune → 迭代
- **两类优化策略**：memory-bound（增大BLOCK/向量化/增stages/融合操作）；compute-bound（增大tile/减少overhead/调warps）
- **常见融合模式**：elementwise fusion（多个小op合并）、reduction fusion（softmax/norm内部融合）、attention fusion（QK^T + softmax + @V合并）
- **Triton适用场景**：自定义算子、融合多个小操作、research prototype
- **黄金法则**：先正确后快速 → 先profile后优化 → 减少数据搬运 → match hardware

---

## 小任务（10分钟）
写出Triton开发的完整流程（用箭头连接，不看笔记）：

```
需求分析 → ___ → ___ → 验证正确性 → ___ → profile → 找瓶颈 → ___ → autotune → ___
```

> 参考：需求分析 → 选择并行策略 → 写naive kernel → 验证正确性 → benchmark → profile → 找瓶颈 → 针对性优化 → autotune → 迭代验证

---

## 自测（5分钟）
**问题1**：从这两周学习中，总结kernel优化的"黄金法则"是什么？（4条）

> (1)先正确后快速——永远先验证正确性；(2)先profile后优化——不要猜测瓶颈，用数据说话；(3)减少数据搬运——fuse操作、提高复用率、减少HBM访问是最有效的优化；(4)match hardware——让计算和访存模式匹配GPU的硬件特性（合并访问、Tensor Core对齐、warp级操作）。

**问题2**：Fused kernel比分开写的kernel快的根本原因是什么？

> 根本原因是减少了HBM访问次数。分开写时，每个小kernel需要从HBM读取输入、写到HBM，下一个kernel再从HBM读取。Fused kernel在SRAM中完成所有中间计算，只有最终输入和输出访问HBM，HBM访问次数从O(n_ops)降为O(2)。

---

## 明日预告
周六深度实操：NCU profiling实战、kernel优化迭代、阅读FlashInfer生产级源码
