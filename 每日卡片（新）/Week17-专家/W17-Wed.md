# Week 17 · 周三（9.17）：Profile自己的Kernel - NCU实战

> 预计时间：60分钟｜类型：工具使用

## 快速回顾（5分钟）
**Q：RMSNorm kernel预期是memory-bound还是compute-bound？为什么？**

> 预期是memory-bound。RMSNorm的arithmetic intensity很低：对每个元素，计算量约5-6次FLOP，但需要读写约4 bytes，intensity约1.5 FLOP/Byte，远低于GPU的ridge point（~156 FLOP/Byte for A100），所以受限于内存带宽。

---

## 精读材料（20分钟）
- NCU文档中的Kernel Profiling流程
- **只读 如何针对Triton生成的kernel做profiling**（关键词：kernel name regex、Triton的PTX编译）
- 重点：了解如何在profile报告中找到自己的Triton kernel

---

## 核心知识点（15分钟）

- **Triton kernel在NCU中的呈现**：Triton kernel编译后变成PTX/SASS，NCU分析的是最终执行的机器码，kernel名称包含函数名和配置参数
- **关注指标优先级**：SOL% → Roofline位置 → Memory/Compute分解 → 具体子模块瓶颈
- **memory-bound的细分**：是HBM带宽不够，还是L2不够，还是L1/shared memory bank conflict
- **compute-bound的细分**：是Tensor Core利用不足，还是FP32/INT单元饱和
- **如何区分"带宽不够"和"带宽够但访问效率低"**：看Memory Throughput是否接近峰值

---

## 小任务（10分钟）
（如有GPU环境）实际运行NCU profile：

```bash
# 准备profiling脚本
cat > profile_rmsnorm.py << 'EOF'
import torch
import triton
# 导入自己的rmsnorm kernel
x = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
w = torch.randn(4096, device='cuda', dtype=torch.float16)
for _ in range(10):  # warmup
    rmsnorm(x, w)
torch.cuda.synchronize()
rmsnorm(x, w)
torch.cuda.synchronize()
EOF

ncu --set full --kernel-name regex:"rmsnorm" -o profile_rmsnorm python profile_rmsnorm.py
```

**如无GPU环境**：根据理论分析填写预期profile结果：

| 指标 | 预期值 | 分析原因 |
|------|-------|---------|
| Memory SOL% | >70% | memory-bound，带宽接近峰值 |
| Compute SOL% | <20% | 计算量小 |
| L1 Hit Rate | ~80% | 行内访问有局部性，行间无 |
| Achieved Occupancy | ~60-80% | BLOCK适中 |

---

## 自测（5分钟）
**问题1**：如果你的kernel在Roofline图中远离屋顶线，可能的原因是什么？

> (1) 内存访问模式不佳（未合并访问、misaligned），实际带宽达不到峰值；(2) occupancy低导致latency hiding不充分；(3) 存在不必要的计算（如冗余的类型转换、多余的mask操作）；(4) 指令级并行度(ILP)不足，pipeline没有填满。

**问题2**：L1 Cache Hit Rate低说明什么问题？如何优化？

> 说明数据访问局部性差，很多访问miss了L1要去L2甚至HBM取数据。可能的原因：访问模式不规则、工作集太大超出L1容量、多个warp竞争导致cache thrashing。优化方向：改善数据布局、调整tiling大小、增加数据复用。

---

## 明日预告
明天根据profile结果进行实际的kernel优化，通过调参提升性能
