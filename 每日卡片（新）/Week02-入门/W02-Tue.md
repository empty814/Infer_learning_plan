# Week 2 · 周二（6.3）：GPU显存层次

> 预计时间：60分钟｜类型：概念理解

## 今日目标
能描述GPU显存层次各层的容量、带宽、作用域，理解数据搬运是GPU程序性能的核心瓶颈。

---

## 快速回顾（5分钟）

**问题**：一个Block内的线程如何共享数据？Warp是多少线程？
> Block内线程通过Shared Memory（片上高速存储）共享数据，并用 `__syncthreads()` 同步。一个Warp固定包含32个线程，是GPU实际调度的最小单位。

---

## 精读材料（25分钟）

- NVIDIA博客：How to Access Global Memory Efficiently in CUDA C/C++ Kernels
  https://developer.nvidia.com/blog/how-access-global-memory-efficiently-cuda-c-kernels/
- **只需读前半部分关于 Memory Hierarchy 和 Coalesced Access 的内容**，不需要看代码实现细节
- 重点关注：各层存储的带宽数量级差异，以及"coalesced access"概念

---

## 核心知识点（15分钟）

- **HBM/GDDR（全局显存）**：5070Ti为16GB GDDR7，带宽约896 GB/s；容量最大，延迟最高
- **L2 Cache**：约48MB，所有SM共享，带宽约数TB/s，程序员不可直接控制
- **Shared Memory / L1**：每SM约128KB，带宽约19 TB/s；程序员可显式控制，是优化的核心工具
- **Register File**：每SM约256KB，每线程私有，访问零延迟，是最快的存储
- **关键比例**：Shared Memory带宽(19 TB/s) / HBM带宽(896 GB/s) ≈ 21倍；数据在片上复用是GPU优化的本质

---

## 小任务（10分钟）

**计算带宽比值**：假设一个矩阵乘法kernel中，某个数据块需要被读取8次。如果从HBM每次读取，总计消耗多少GB/s带宽？如果先搬到Shared Memory再复用，等效节省了多少倍带宽？

> 参考答案：从HBM读8次的带宽消耗是单次的8倍。搬到Shared Memory后，HBM只读1次，后续7次从Shared Memory读取（带宽约21×），等效节省了约8倍的HBM带宽占用。这正是Flash Attention使用tiling的核心动机。

---

## 自测（5分钟）

**问题1**：Shared Memory比HBM快约多少倍？
> 约21倍。Shared Memory带宽约19 TB/s，HBM带宽约896 GB/s，19000/896 ≈ 21倍。

**问题2**：为什么Flash Attention把数据搬到Shared Memory计算？
> 标准Attention需要反复从HBM读写巨大的N×N注意力矩阵，带宽成为瓶颈。Flash Attention通过分块（tiling）将数据搬到Shared Memory中完成计算，利用约21倍于HBM的片上带宽，大幅降低HBM访问次数。

---

## 明日预告
明天学习Tensor Core：它做的是什么运算，为什么比普通CUDA Core快一个数量级。
