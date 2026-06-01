# Week 17 · 周二（9.16）：Nsight Compute入门 - 判断性能瓶颈

> 预计时间：60分钟｜类型：工具学习

## 快速回顾（5分钟）
**Q：CUTLASS的Threadblock tile对应GPU硬件的什么层次？**

> 对应一个SM上的CTA（线程块），所有线程共享L1/Shared Memory。CUTLASS进一步将Threadblock tile划分为Warp tile（对应warp），再划分为Instruction tile（对应Tensor Core MMA指令）。Triton的BLOCK只指定了Threadblock tile这一层，下面的层次由编译器自动处理。

---

## 精读材料（25分钟）
- NVIDIA Nsight Compute用户手册：https://docs.nvidia.com/nsight-compute/NsightCompute/index.html
- **只读 Quick Start Guide 和 Key Metrics 部分**
- 重点：SOL%（Speed Of Light）的含义、如何判断memory-bound还是compute-bound、Roofline图的解读

---

## 核心知识点（15分钟）

- **ncu命令行**：`ncu --set full -o output_file python script.py` 生成完整profile报告
- **Roofline图**：x轴=arithmetic intensity(FLOP/Byte)，y轴=TFLOPS，kernel点在屋顶线下方
- **Speed Of Light (SOL%)**：实际性能占理论峰值的百分比，分compute SOL%和memory SOL%
- **判断瓶颈**：memory SOL% > compute SOL% → memory-bound；反之 → compute-bound
- **关键指标**：Achieved Occupancy（SM利用率）、L1/L2 Cache Hit Rate、Memory Throughput

---

## 小任务（10分钟）
理论预判各kernel的瓶颈类型（文字分析，不需要实际运行NCU）：

- **Vector Addition**（只做加法，没有数据复用）：
  - Arithmetic intensity ≈ 1 FLOP / (3×4B读写) ≈ 0.08 FLOP/Byte
  - 远低于A100的ridge point（~156 FLOP/Byte）
  - 结论：**memory-bound**

- **RMSNorm**（sum(x^2)的计算）：
  - 每个元素约5-6次FLOP，需要读写约4 bytes
  - Intensity ≈ 1.5 FLOP/Byte
  - 结论：**memory-bound**

- **GEMM（大矩阵）**：
  - 对大方阵n=4096，intensity ≈ n/3 ≈ 1365 FLOP/Byte
  - 远高于ridge point
  - 结论：**compute-bound**

---

## 自测（5分钟）
**问题1**：如何从NCU报告中判断kernel是memory-bound还是compute-bound？

> 看Speed Of Light面板中的两个关键指标：如果Memory SOL%远高于Compute SOL%（如内存达到80%峰值但计算只有30%），说明是memory-bound；反之如果Compute SOL%高，则是compute-bound。也可以看Roofline图中kernel点的位置在斜坡（memory-bound）还是平顶（compute-bound）。

**问题2**：Achieved Occupancy低会导致什么问题？

> Occupancy是实际活跃warp数与SM最大warp数的比值。低occupancy意味着SM上的活跃warp少，当某些warp等待内存数据时，没有足够的其他warp来填充空闲计算周期（latency hiding不充分），导致GPU利用率低。常见原因：寄存器使用过多、shared memory占用过大。

---

## 明日预告
明天用NCU对自己写的Triton kernel进行实际profiling，定位实际性能瓶颈
