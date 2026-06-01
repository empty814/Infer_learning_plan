# Week 17 · 周四（9.18）：Kernel优化实践 - 调参提升性能

> 预计时间：60分钟｜类型：优化实践

## 快速回顾（5分钟）
**Q：如何区分"带宽不够"和"带宽够但访问效率低"两种memory-bound情况？**

> 看NCU中Memory Throughput是否接近峰值。如果throughput已经接近HBM带宽峰值（如90%+），说明确实是带宽瓶颈，需要减少数据搬运量（算法优化、降低精度）。如果throughput远低于峰值，说明访问效率有问题，需要优化访问模式（合并访问、减少bank conflict、改善cache利用）。

---

## 精读材料（20分钟）
- Triton Performance Tips（官方文档）
- **只读关于 num_warps、num_stages 和 BLOCK_SIZE 对性能影响的部分**
- 重点：memory-bound和compute-bound各自的优化方向

---

## 核心知识点（15分钟）

- **向量化加载**：Triton的tl.load在BLOCK_SIZE对齐时自动使用128-bit向量化加载（一次读8个float16）
- **增大BLOCK_SIZE（memory-bound）**：减少循环次数和kernel launch overhead，但增加SRAM压力
- **num_warps选择**：memory-bound kernel用更多warps（8-16）来隐藏延迟；compute-bound用适中warps（4-8）
- **num_stages选择**：更多stages更好隐藏内存延迟（软件流水线预取），但消耗更多寄存器
- **大原则**：增大block减少overhead，增大stages增加预取，但都有上限（受SRAM/寄存器约束）

---

## 小任务（10分钟）
（有GPU环境）对RMSNorm kernel做系统性调参：

记录优化日志：

| 优化措施 | 参数变化 | 耗时(ms) | Speedup | 备注 |
|---------|---------|---------|---------|------|
| 基线 | BLOCK=1024, warps=4, stages=2 | X | 1.0x | |
| 增大BLOCK | BLOCK=4096, warps=4, stages=2 | | | |
| 增大warps | BLOCK=4096, warps=8, stages=2 | | | |
| 增大stages | BLOCK=4096, warps=8, stages=4 | | | |

（无GPU环境）分析：增大BLOCK_SIZE为什么能提升memory-bound kernel的性能？

> 参考：(1)减少了循环迭代次数，降低循环控制开销；(2)更大的连续访问块更容易触发高效的合并内存访问；(3)每个program处理更多数据，减少总program数量从而减少launch和调度开销。但BLOCK_SIZE过大会超出SRAM容量或降低occupancy。

---

## 自测（5分钟）
**问题1**：num_stages从2增到4，对memory-bound kernel有什么影响？

> 更多stages意味着更深的软件流水线，可以同时有更多in-flight的内存请求。当kernel在计算当前数据时，已经在预取后续2-3个block的数据。这更好地隐藏了内存延迟，提高有效带宽利用率。代价是需要更多寄存器/shared memory来缓存预取数据。

**问题2**：什么情况下优化会导致性能反而下降？

> (1) BLOCK太大导致occupancy严重下降，SM上只能放1个block，latency hiding不足；(2) num_stages太多导致register spilling（寄存器溢出到local memory，速度极慢）；(3) tile太大导致边界处理的浪费比例增加（对于非对齐的矩阵size）。

---

## 明日预告
明天做算子开发总结，整理Triton开发的完整workflow和常见优化手段
