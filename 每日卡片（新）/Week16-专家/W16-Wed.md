# Week 16 · 周三（9.10）：Triton - 写Fused RMSNorm

> 预计时间：60分钟｜类型：动手编程

## 快速回顾（5分钟）
**Q：为什么fused softmax比naive实现快？核心原因是什么？**

> fused softmax把max、subtract、exp、sum、divide全部在SRAM中完成，只需1次HBM读+1次HBM写。而naive实现需要4次HBM读+1次HBM写。核心原因：HBM带宽是GPU最稀缺的资源，减少HBM访问次数是GPU算子优化的第一原则。

---

## 精读材料（20分钟）
- RMSNorm论文：https://arxiv.org/abs/1910.07467（只读Abstract了解公式）
- 对照D107（Fused Softmax）回顾，理解RMSNorm与Softmax的相似性（都是行级reduction后逐元素操作）
- **重点**：RMSNorm公式 `x / sqrt(mean(x^2) + eps) * w`，以及如何在Triton中实现

---

## 核心知识点（15分钟）

- **RMS计算**：先算x^2的均值（`sum(x^2)/hidden_dim`），再开根号加eps
- **每个program处理一行**（一个token的hidden_dim维度）
- **weight参数w**：可学习的，shape=(hidden_dim,)，所有行共享
- **eps防止除零**：通常取1e-6
- **与Softmax的相似性**：都是行级reduction后逐元素操作，但RMSNorm省去了减均值步骤（只有scale，没有shift）

---

## 小任务（10分钟）
写出RMSNorm kernel的伪代码框架（不需要完整可运行代码，写出关键步骤即可）：

```python
@triton.jit
def rmsnorm_kernel(X, W, Out, stride, hidden_dim, eps, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    # 1. 计算偏移
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < hidden_dim

    # 2. 加载数据
    x = tl.load(___, mask=mask, other=0.0)
    w = tl.load(___, mask=mask, other=0.0)

    # 3. 计算RMS
    x_sq = x * x
    mean_sq = tl.sum(x_sq, axis=0) / hidden_dim
    rms = tl.sqrt(mean_sq + eps)

    # 4. 归一化
    out = x / rms * w

    # 5. 写回
    tl.store(___, out, mask=mask)
```

---

## 自测（5分钟）
**问题1**：RMSNorm相比LayerNorm少了什么操作？这带来什么好处？

> RMSNorm省去了计算均值和减均值的步骤（不做center操作，只做scale）。好处是：减少了一次reduction操作（不需要算mean），减少了一次逐元素减法，计算量更小，速度更快。实验表明性能与LayerNorm相当但速度更快，所以LLaMA等模型都用RMSNorm。

**问题2**：如果hidden_dim非常大（超过BLOCK_SIZE），Triton kernel需要怎么修改？

> 需要用循环分多次加载数据：外层循环遍历多个block，累加x^2的部分和，循环结束后计算mean_sq和rms。然后再循环一次，逐block加载x、normalize并写回。增加了复杂度但支持任意hidden_dim。

---

## 明日预告
明天学习Triton矩阵乘法，理解GEMM的2D tiling策略和K维累加的编程模式
