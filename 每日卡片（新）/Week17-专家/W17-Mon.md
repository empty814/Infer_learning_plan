# Week 17 · 周一（9.15）：CUTLASS概览 - 三层抽象与Triton对比

> 预计时间：60分钟｜类型：概念学习

## 快速回顾（5分钟）
**Q：Flash Attention使用了Online Softmax，需要维护哪两个变量？rescale操作是什么？**

> 维护 m（当前最大值）和 l（当前exp求和）。当遇到新的更大max值m_new时，之前的acc需要乘以 exp(m_old - m_new) 进行修正，因为之前的acc是以m_old为基准计算的，需要统一到m_new的基准下。

---

## 精读材料（25分钟）
- CUTLASS GitHub README的Architecture Concepts部分：https://github.com/NVIDIA/cutlass
- Lei Mao的CUTLASS博客（如有）
- **只读 三层tile层次的描述**，以及一个简单的GEMM示例代码的模板参数结构
- 重点：理解三层抽象，以及与Triton的对比（效率 vs 开发难度）

---

## 核心知识点（15分钟）

- **Threadblock tile**：分配给一个CTA（Cooperative Thread Array）的计算，对应一个SM上的thread block，所有线程共享L1/Shared Memory
- **Warp tile**：Threadblock tile进一步划分给各个warp（32线程），每个warp负责一部分计算
- **Instruction tile**：最小计算单元，对应一次MMA（Matrix Multiply-Accumulate）指令（如16×8×16）
- **Triton对应关系**：Triton的BLOCK相当于Threadblock tile，warp和instruction级别由编译器自动处理
- **性能差异**：Triton可达~90% cuBLAS，CUTLASS专家手工优化可达~99% cuBLAS

---

## 小任务（10分钟）
制作对比表（文字填写）：

| 维度 | Triton | CUTLASS |
|------|--------|---------|
| 语言 | Python DSL | C++ Template |
| 编程粒度 | Block级 | Thread级 |
| Warp调度 | 编译器自动 | 手动控制 |
| 开发效率 | 高（几十行）| 低（几百行）|
| 极限性能 | ~90% cuBLAS | ~99% cuBLAS |
| 适用场景 | research/prototype | 生产级核心算子 |

---

## 自测（5分钟）
**问题1**：CUTLASS为什么比Triton能达到更高性能？

> CUTLASS允许手动控制每一层细节：warp分配、shared memory管理、bank conflict处理、指令调度。这些细节Triton的编译器自动处理，而编译器的自动决策不一定是最优的。专家可以针对特定硬件和问题做到极致优化。

**问题2**：MMA指令"16×8×16"是什么含义？

> 表示一次Tensor Core MMA指令计算D = A×B + C，其中A是16×16矩阵，B是16×8矩阵，C/D是16×8矩阵。即一条指令完成16×8×16 = 2048次乘加运算。具体shape取决于数据类型和GPU架构。

---

## 明日预告
明天学习Nsight Compute，掌握用NCU分析单个kernel性能瓶颈的方法
