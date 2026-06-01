# Week 17 · 周六（9.20）：实操深化——NCU Profiling + Kernel优化迭代 + FlashInfer源码阅读

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第一小时NCU profiling → 第二小时优化迭代 → 第三小时FlashInfer源码

## 今日目标
通过NCU分析定位kernel瓶颈，系统优化自己的kernel，阅读生产级attention代码理解工程差距

---

## 第一小时：NCU Profiling实战（60分钟）

### 任务1：Profile RMSNorm kernel（25分钟）

（有GPU环境）运行：
```bash
ncu --set full --kernel-name regex:"rmsnorm" -o profile_rmsnorm python profile_rmsnorm.py
```

查看报告并记录：
| 指标 | 实测值 | 含义 |
|------|-------|------|
| Memory Throughput (SOL%) | | |
| Compute Throughput (SOL%) | | |
| L1 Hit Rate | | |
| L2 Hit Rate | | |
| Achieved Occupancy | | |
| 瓶颈判断 | memory-bound / compute-bound | |

### 任务2：Profile Triton GEMM kernel（25分钟）

（有GPU环境）对比分析：

```bash
ncu --set full --kernel-name regex:"gemm" -o profile_gemm python profile_gemm.py
```

记录：
| 指标 | GEMM(1024) | GEMM(4096) | 对比 |
|------|-----------|-----------|------|
| Compute SOL% | | | |
| Memory SOL% | | | |
| Tensor Core Utilization | | | |
| 瓶颈类型 | | | |

（无GPU环境）：根据理论分析绘制两个kernel在Roofline图中的预期位置，标注为什么GEMM是compute-bound

### 任务3：分析差距（10分钟）
对比自己的GEMM和理想cuBLAS的差距：
- 如果Compute SOL%只有40%，说明什么？（Tensor Core利用不足？tile设计不合理？）
- 如果Memory SOL%很高但Compute SOL%低，说明什么？

---

## 第二小时：Kernel优化迭代（60分钟）

### 任务4：系统优化RMSNorm（30分钟）

基于profile结论（memory-bound），应用以下优化并记录speedup：

**优化1：增大BLOCK_SIZE**
- 基线：BLOCK_SIZE=1024
- 修改：BLOCK_SIZE=2048，再试4096
- 记录每次的speedup

**优化2：增加warps**
- 从num_warps=4改为8，再试16
- 观察是否有收益，分析原因

**优化3：增加stages**
- 从num_stages=2改为3，再试4
- 观察内存延迟是否被更好地隐藏

**记录完整优化日志：**
| 配置 | BLOCK | warps | stages | ms | Speedup |
|------|-------|-------|--------|----|----|
| 基线 | 1024 | 4 | 2 | | 1.0x |
| opt1 | 4096 | 4 | 2 | | |
| opt2 | 4096 | 8 | 2 | | |
| opt3 | 4096 | 8 | 4 | | |
| 最优 | | | | | |

### 任务5：GEMM优化探索（30分钟）

如果GEMM的compute-bound但Tensor Core利用率低（<60%），尝试：
- 增大BLOCK_M/BLOCK_N（如从64×64增到128×128）减少块数和launch overhead
- 调整BLOCK_K（32→64→128）平衡SRAM使用和循环次数
- 记录不同tile配置的TFLOPS

---

## 第三小时：阅读FlashInfer源码（60分钟）

### 任务6：阅读FlashInfer的decode attention kernel（40分钟）

访问：https://github.com/flashinfer-ai/flashinfer

找到decode attention的核心文件（`flashinfer/src/` 或 `csrc/`目录）

重点理解以下3个设计决策（阅读后写下自己的理解）：

**设计1：Paged KV Cache的layout**
- KV数据如何通过page table间接寻址
- 与自己的简化版Flash Attention（连续KV）的区别

**设计2：Variable-length batch的处理**
- 如何处理batch内不同sequence长度
- ragged tensor vs padded tensor的设计选择

**设计3：Split-K策略**
- 为什么长KV需要split给多个block并行处理
- reduce阶段如何正确合并partial attention（提示：需要用Online Softmax方式）

### 任务7：总结工程差距（20分钟）

对比自己的简化Flash Attention实现（D111）和FlashInfer的生产级实现，列出至少5个工程上的差距：

1. ___
2. ___
3. ___
4. ___
5. ___

---

## 完成Checklist
- [ ] RMSNorm NCU profile完成，记录了主要瓶颈指标
- [ ] RMSNorm优化日志填写完整，找到最优配置
- [ ] GEMM优化探索完成
- [ ] FlashInfer三个设计决策理解并写下笔记
- [ ] 总结了与生产级实现的工程差距
- [ ] 能用"先profile后优化"流程完整描述一次优化迭代
