# Week 16 · 周六（9.13）：实操深化——实现3个Triton Kernel + Benchmark + Autotune

> 预计时间：180分钟｜类型：综合编程实操
> 建议节奏：第一小时实现3个kernel → 第二小时benchmark和分析 → 第三小时Autotune + Fused Attention

## 今日目标
实现本周学习的三个Triton kernel，完成benchmark对比，掌握autotune机制

---

## 第一小时：实现3个kernel（60分钟）

### 任务1：Vector Addition（15分钟）
实现并运行通过（参考Tutorial 1）：
```python
@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(out_ptr + offsets, output, mask=mask)
```
验证：与 `torch.add` 结果一致（误差 < 1e-5）

### 任务2：Fused RMSNorm（20分钟）
自己完整实现（不看笔记，只凭理解）：
- PyTorch reference实现（2行代码）
- Triton kernel（根据昨天的伪代码框架完整实现）
- 验证正确性，确保误差 < 1e-5

### 任务3：GEMM（25分钟）
参考Tutorial 3实现基础Triton GEMM：
- 处理二维grid（pid_m, pid_n）
- K维循环 + accumulator
- 处理边界mask
- 验证与 `torch.matmul` 一致

---

## 第二小时：Benchmark分析（60分钟）

### 任务4：测量所有kernel的性能（30分钟）
使用 `triton.testing.do_bench` 测量：

```python
import triton.testing

# Vector Addition
ms = triton.testing.do_bench(lambda: add_kernel_wrapper(x, y))
gb_per_s = (3 * x.numel() * x.element_size()) / ms * 1e-6  # GB/s

# RMSNorm
ms = triton.testing.do_bench(lambda: rmsnorm_triton(x, w))

# GEMM（不同size）
for size in [512, 1024, 2048, 4096]:
    a = torch.randn(size, size, device='cuda', dtype=torch.float16)
    b = torch.randn(size, size, device='cuda', dtype=torch.float16)
    ms = triton.testing.do_bench(lambda: matmul_triton(a, b))
    tflops = 2 * size**3 / ms / 1e9
    print(f"M=N=K={size}: {tflops:.2f} TFLOPS")
```

记录结果：

| Kernel | 规模 | 我的Triton | cuBLAS/torch | 比值 |
|--------|------|-----------|-------------|------|
| Vector Add | n=10M | ? GB/s | ? GB/s | ? |
| RMSNorm | 4096×4096 | ? ms | ? ms | ? |
| GEMM | M=N=K=1024 | ? TFLOPS | ? TFLOPS | ? |
| GEMM | M=N=K=4096 | ? TFLOPS | ? TFLOPS | ? |

### 任务5：分析差距原因（30分钟）
对于GEMM的性能差距，尝试手动调整参数观察影响：

| BLOCK_M | BLOCK_N | BLOCK_K | TFLOPS | 变化 |
|---------|---------|---------|--------|------|
| 64 | 64 | 32 | | 基线 |
| 128 | 128 | 32 | | |
| 128 | 128 | 64 | | |

---

## 第三小时：Triton Autotune（60分钟）

### 任务6：给RMSNorm加Autotune（25分钟）
```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4, num_stages=2),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=8, num_stages=2),
        triton.Config({'BLOCK_SIZE': 4096}, num_warps=8, num_stages=3),
        triton.Config({'BLOCK_SIZE': 8192}, num_warps=16, num_stages=4),
    ],
    key=['hidden_dim'],
)
@triton.jit
def rmsnorm_kernel_autotuned(...):
    ...
```
运行并观察：autotune选择了哪组config？比手动选择快多少？

### 任务7：给GEMM加Autotune（25分钟）
为GEMM kernel添加autotune，至少6组configs（不同BLOCK_M/BLOCK_N/BLOCK_K/num_warps组合）

观察：
- autotune总共测试了多少组config（每组需要多少时间）
- 最终选择的最优config是什么
- 与基线相比提升了多少%

### 任务8：Fused Attention概念预习（10分钟）
阅读Triton Tutorial 6的前一半：https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
理解Online Softmax在Flash Attention中的应用，明天实现。

---

## 完成Checklist
- [ ] Vector Addition实现完成，正确性验证通过
- [ ] Fused RMSNorm实现完成，误差<1e-5
- [ ] GEMM实现完成，正确性验证通过
- [ ] Benchmark数据记录完整
- [ ] RMSNorm autotune运行完成，记录最优config
- [ ] GEMM autotune运行完成，对比手动tuning
- [ ] 能说清为什么fused kernel比分开写的kernel快
