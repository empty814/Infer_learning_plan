# Week 2 · 周三（6.4）：Tensor Core

> 预计时间：60分钟｜类型：概念理解

## 今日目标
能解释Tensor Core执行的运算类型，以及不同精度下算力差异对LLM推理加速的意义。

---

## 快速回顾（5分钟）

**问题**：GPU的Shared Memory每SM容量大约多少？为什么它比HBM重要？
> 每SM约128KB，带宽约19 TB/s，是HBM的约21倍。因为GPU程序的主要耗时不在计算本身，而在数据搬运；最大化片上存储复用、减少HBM访问是性能优化的核心。

---

## 精读材料（20分钟）

- NVIDIA博客：Programming Tensor Cores in CUDA 9
  https://developer.nvidia.com/blog/programming-tensor-cores-cuda-9/
- **只需读 "What are Tensor Cores?" 和 "Tensor Core Operations" 两节**
- 重点关注：MMA操作的矩阵维度，以及不同精度下吞吐的倍数关系

---

## 核心知识点（15分钟）

- **Tensor Core基本操作**：矩阵乘累加（MMA）：D = A × B + C，一条指令完成一个小矩阵块的乘法和加法
- **支持多种精度**：FP32、FP16、BF16、TF32、INT8、FP8；Blackwell架构新增FP4支持
- **精度与算力的关系**：精度越低，同等硬件能处理的运算越多；FP8算力约为FP16的2倍，FP4约为FP8的2倍
- **训练 vs 推理的精度选择**：训练通常用BF16（梯度需要足够精度），推理可用INT4/FP8（只需结果准确即可）
- **量化加速本质**：用更低精度来换取更高的Tensor Core吞吐，同时减小模型体积、降低HBM带宽需求

---

## 小任务（10分钟）

**手算精度倍数**：假设5070Ti FP16 Tensor Core算力为X TFLOPS。根据"每降一级精度算力翻倍"的规律，估算INT8、FP8、FP4各自的算力是FP16的几倍？如果7B INT4模型的模型权重从FP16的14GB缩小到3.5GB，理论decode token/s提升几倍？

> 参考答案：INT8约2倍FP16，FP8约2倍FP16，FP4约4倍FP16（Blackwell）。权重缩小4倍（14GB→3.5GB），decode阶段是memory-bound，理论token/s也提升约4倍（从~64到~256 tok/s）。

---

## 自测（5分钟）

**问题1**：Tensor Core的基本操作是什么？与CUDA Core有何不同？
> Tensor Core执行矩阵乘累加（MMA）：D = A × B + C，一条指令完成整个小矩阵块的运算。CUDA Core每次只做一个标量的乘法或加法，吞吐量比Tensor Core低一个数量级。

**问题2**：为什么量化到FP8/INT4能加速推理？
> 两个原因：(1) 模型体积缩小，从HBM加载权重的时间减少（对memory-bound的decode阶段直接提速）；(2) Tensor Core处理低精度数据的吞吐更高（FP8约为FP16的2倍），同等硬件每秒能完成更多运算。

---

## 明日预告
明天用公式计算5070Ti跑不同模型的理论最大decode速度，理解"带宽即速度"的核心等式。
