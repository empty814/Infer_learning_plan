# Week 16 · 周四（9.11）：Triton - 矩阵乘法（GEMM）

> 预计时间：60分钟｜类型：动手编程

## 快速回顾（5分钟）
**Q：RMSNorm kernel中，为什么每个program处理一行而不是一列？**

> 因为RMSNorm是沿hidden_dim维度做归一化（每个token独立），需要一行数据完成reduction（计算RMS需要整行的x^2均值）。如果按列处理，一个program无法获得计算RMS所需的全部信息。此外，行连续存储在内存中，按行访问更cache-friendly。

---

## 精读材料（25分钟）
- Triton官方Tutorial 3：https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html
- **只读 Matrix Multiplication Tutorial 的前一半**，重点理解：
  - 二维grid的设计（pid_m和pid_n）
  - K维循环累加的思路
  - accumulator的用途

---

## 核心知识点（15分钟）

- **二维grid**：program_id沿M和N两个维度分配，每个program负责C的一个(BLOCK_M × BLOCK_N)块
- **K维循环累加**：外循环沿K维度步进BLOCK_K，每步加载A的(BLOCK_M×BLOCK_K)和B的(BLOCK_K×BLOCK_N)
- **累加器(accumulator)**：初始化为零矩阵，每次循环 `acc += tl.dot(a_block, b_block)`
- **BLOCK_K不能太大**：受限于SRAM容量，A_block + B_block必须fit在shared memory中
- **accumulator为什么用float32**：矩阵乘法涉及大量累加操作，float16精度不够，用float32累加防止精度损失

---

## 小任务（10分钟）
计算一个program需要的SRAM大小（BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, fp16）：

SRAM需求 = (BLOCK_M × BLOCK_K + BLOCK_K × BLOCK_N) × 2B
= (128×32 + 32×128) × 2
= ___ bytes = ___ KB

GPU上A100的L1/shared memory约为192KB/SM，这意味着一个SM最多能同时运行___个这样的block？

> 参考：SRAM = 16KB × 2 = 16KB（A_block）+ 16KB（B_block）= 16KB（两块交替）+accumulator(128×128×4B=64KB)。实际计算较复杂，关键是BLOCK参数选择需要fit在L1/shared memory中。

---

## 自测（5分钟）
**问题1**：为什么GEMM需要沿K维度做循环而不是一次加载完？

> 因为K维度通常很大（如4096），如果一次加载A的整行(BLOCK_M × K)，数据量远超SRAM容量。通过分块循环，每次只需在SRAM中存放(BLOCK_M × BLOCK_K) + (BLOCK_K × BLOCK_N)大小的数据，用有限的SRAM完成大规模矩阵乘法。

**问题2**：tl.dot底层映射到GPU的什么指令？

> tl.dot映射到GPU Tensor Core的MMA（Matrix Multiply-Accumulate）指令，这是专门为矩阵乘法设计的硬件单元，相比普通CUDA核心效率高4-8倍（对FP16计算）。

---

## 明日预告
明天对自己的Triton GEMM做Benchmark，量化与cuBLAS的性能差距，理解差距来源
