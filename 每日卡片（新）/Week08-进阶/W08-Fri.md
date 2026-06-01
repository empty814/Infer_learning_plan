# Week 8 · 周五（7.18）：FlashAttention-2的三大改进

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解FA v2相比v1的三个关键改进，以及为什么这些改进能将硬件利用率从25-40%提升到50-73%

---

## 快速回顾（5分钟）

**问题**：FA v1的IO复杂度是O(N²d²/M)，实验上比标准attention快多少？这种加速主要体现在什么地方？

> FA v1在N=8192、A100上约快6-7倍（IO层面），实际端到端加速约3-4倍（因为还有非IO的开销）。加速主要体现在：不将N×N矩阵写入HBM，前向减少约3次大规模HBM读写，反向减少存储S/P矩阵的O(N²)显存。

---

## 精读材料（20分钟）

- FlashAttention-2论文（Dao, 2023）：https://arxiv.org/abs/2307.08691
- **只需读**：Abstract + Section 3（三大改进的描述部分）
- 重点关注：循环顺序改变后，output的写回次数如何变化？非matmul操作为什么在GPU上更"贵"？

---

## 核心知识点（15分钟）

- **改进1——交换循环顺序（外Q内KV）**：v2将外循环改为遍历Q，内循环遍历KV；每个Q block只加载1次，遍历完所有KV后才写回O一次；v1中每个Q block被写回N/Bc次 → v2减少到1次，大幅减少output的HBM写入
- **改进2——减少非matmul FLOPs**：v1每个内循环迭代都除以l_i做rescale；v2推迟到所有KV处理完后做一次最终除法；因为非matmul操作（逐元素除法、exp等）只能用CUDA Core（约19.5 TFLOPS），而matmul可用Tensor Core（312 TFLOPS），非matmul操作吞吐量低16倍
- **改进3——Warp级并行**：v1中4个warp计算S矩阵的不同列，需要通信来合并softmax；v2中4个warp处理Q的不同行，各自独立完成整行attention，无需warp间通信，减少同步开销
- **综合效果**：A100上硬件利用率从25-40%提升到50-73%，实际速度约为v1的2倍

---

## 小任务（10分钟）

**计算output写回次数的差异**：设N=8192, Br=128, Bc=192。
- v1中每个Q block的输出被写回几次？总output写回量是多少？
- v2中每个Q block的输出被写回几次？总output写回量是多少？
- 两者差几倍？

> 参考答案：v1：每个Q block写回N/Bc = 8192/192 ≈ 43次，总写 ≈ (N/Br) × (N/Bc) × Br×d×2B = 8192²×128/192×2B ≈ 73MB。v2：每个Q block写回1次，总写 = (N/Br) × Br×d×2B = N×d×2B = 8192×128×2B ≈ 2MB。差约43倍（即减少了43倍的output写入）。

---

## 自测（5分钟）

**问题1**：FA v2为什么把外循环改成遍历Q而非KV？

> 因为output O与Q对应——每个Q block有一个对应的O block。外循环Q时，一个Q block在整个内循环期间驻留在SRAM，遍历完所有KV后才把最终O写回HBM一次。这比v1中每次外循环都要读写O（N/Bc次）大大减少了HBM访问。

**问题2**：为什么减少非matmul FLOPs能显著提速？GPU不是FLOPs很充足吗？

> 因为matmul可以利用Tensor Core（如A100的312 TFLOPS FP16），而非matmul操作（逐元素除法、exp等）只能用CUDA Core（约19.5 TFLOPS）。非matmul操作的吞吐量低16倍。减少它们能让更多时间花在高效的matmul上，提高整体硬件利用率。

---

## 明日预告
周六集中完成本周所有重型动手任务：IO复杂度完整推导、数值对比计算、Online Softmax验证。
