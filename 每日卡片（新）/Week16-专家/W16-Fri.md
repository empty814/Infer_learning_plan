# Week 16 · 周五（9.12）：GEMM Benchmark与CUTLASS概览

> 预计时间：60分钟｜类型：性能分析

## 快速回顾（5分钟）
**Q：GEMM中accumulator为什么用float32而不是float16？**

> 矩阵乘法涉及大量累加操作，float16的精度有限（尾数只有10bit），多次累加会导致严重的精度损失。用float32做累加（mixed precision），最后写回时可以转回float16，兼顾精度和性能。这是所有深度学习框架的标准做法。

---

## 精读材料（20分钟）
- CUTLASS官方文档概览：https://github.com/NVIDIA/cutlass
- **只读 CUTLASS的架构概览部分**（README中的Architecture Concepts）
- 重点理解：CUTLASS的三层tile层次抽象（Threadblock/Warp/Instruction），与Triton的对应关系

---

## 核心知识点（15分钟）

- **GEMM benchmark公式**：TFLOPS = 2×M×N×K / (time_ms×1e-3) / 1e12
- **A100 FP16 Tensor Core峰值**：312 TFLOPS，实际达到60-80%就算优秀
- **cuBLAS优化手段**：精细tiling、double buffering（预取下一块数据）、Tensor Core最优调度、swizzle减少bank conflict
- **CUTLASS三层tile**：Threadblock tile（CTA级）→ Warp tile（Warp级）→ Instruction tile（MMA指令级，如16×8×16）
- **Triton vs CUTLASS**：Triton开发效率高（~90% cuBLAS），CUTLASS能达到~99% cuBLAS但开发复杂度极高

---

## 小任务（10分钟）
估算Triton GEMM的理论TFLOPS（无GPU时做理论分析）：

假设M=N=K=4096，FP16矩阵：
- 计算量 = 2 × 4096 × 4096 × 4096 = ___ FLOPs ≈ ___ TFLOPS·ms
- 如果执行时间 = 5ms：实际TFLOPS = ___
- A100峰值利用率 = ___ %

如果cuBLAS执行同样任务用3ms，cuBLAS的利用率 = ___ %

> 参考：计算量≈134 GFLOPs。5ms时≈26.8 TFLOPS（占A100峰值8.6%，说明kernel需要优化）。3ms时≈44.8 TFLOPS（14.4%）。实际好的GEMM实现能达到200+ TFLOPS。

---

## 自测（5分钟）
**问题1**：为什么小矩阵时Triton和cuBLAS的差距可能更大？

> 小矩阵时计算量少，kernel launch overhead和调度开销占比更大。cuBLAS针对各种size有预调优的kernel，而Triton的通用kernel在小size上可能无法充分利用GPU资源（occupancy低，SM利用率不足）。

**问题2**：CUTLASS的三层tile分别对应GPU硬件的什么层次？

> Threadblock tile对应一个SM上的CTA（线程块），所有线程共享L1/Shared Memory；Warp tile对应一个warp（32个线程），warp内线程同步执行；Instruction tile对应Tensor Core的一次MMA指令，是硬件能执行的最小矩阵运算单元。

---

## 明日预告
周六实操：完整实现Vector Addition/RMSNorm/GEMM三个kernel，做benchmark对比，学习Triton Autotune
