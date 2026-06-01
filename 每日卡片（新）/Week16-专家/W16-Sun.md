# Week 16 · 周日（9.14）：Fused Attention + 综合思考 + Week 16 总结

> 预计时间：180分钟｜类型：编程实战 + 综合总结
> 建议节奏：第一小时实现Fused Attention → 第二小时综合思考 → 第三小时Week总结

## 今日目标
实现简化版Flash Attention kernel，完成算子开发的综合思考，写出Week总结

---

## 第一小时：Fused Attention实现（60分钟）

### 任务1：实现简化版Flash Attention（单head，固定head_dim=64）

参考Triton Tutorial 6，实现以下kernel框架：

```python
@triton.jit
def flash_attn_kernel(Q, K, V, Out, seq_len, head_dim, BLOCK_KV: tl.constexpr):
    # 每个program处理Q的一行（一个query token）
    q_idx = tl.program_id(0)

    # 加载当前query的完整向量
    q_off = tl.arange(0, head_dim)
    q = tl.load(Q + q_idx * head_dim + q_off)  # (head_dim,)

    # 初始化Online Softmax状态
    m = float('-inf')  # 当前最大值
    l = 0.0           # 当前exp求和
    acc = tl.zeros((head_dim,), dtype=tl.float32)  # 输出累加器

    # 外循环：遍历KV blocks
    for kv_start in range(0, seq_len, BLOCK_KV):
        kv_off = kv_start + tl.arange(0, BLOCK_KV)
        mask = kv_off < seq_len

        k_block = tl.load(K + kv_off[:, None] * head_dim + q_off[None, :], mask=mask[:, None])
        v_block = tl.load(V + kv_off[:, None] * head_dim + q_off[None, :], mask=mask[:, None])

        # QK点积
        qk = tl.sum(q[None, :] * k_block, axis=1)  # (BLOCK_KV,)

        # Online Softmax更新
        m_new = tl.maximum(m, tl.max(qk, axis=0))
        correction = tl.exp(m - m_new)
        l = l * correction + tl.sum(tl.exp(qk - m_new), axis=0)
        acc = acc * correction + tl.sum(tl.exp(qk - m_new)[:, None] * v_block, axis=0)
        m = m_new

    # 最终归一化
    out = acc / l
    tl.store(Out + q_idx * head_dim + q_off, out.to(tl.float16))
```

**验证**：与 `torch.nn.functional.scaled_dot_product_attention` 对比（不含causal mask），误差 < 1e-4

**测试**：seq_len=512/1024/2048，比较与标准attention的内存使用和速度

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：从Vector Addition到Flash Attention，Triton kernel的复杂度变化体现在哪些方面？

> 参考：从VecAdd到FlashAttn的演进：(1)并行维度：1D(元素级)→2D(tile级)→按query行；(2)数据依赖：独立元素→K维循环累加→跨KV block的Online Softmax状态维护；(3)内存模式：简单连续读写→2D tile读写→内外循环嵌套的随机KV访问；(4)数值稳定性：无需处理→float32累加→Online Softmax的rescale机制。

**思考题2**（20分钟）：什么时候应该用Triton，什么时候用PyTorch内置算子，什么时候用CUTLASS？

> 用PyTorch内置算子：标准操作（matmul, layernorm, attention）已有高度优化的实现。用Triton：(1)需要融合多个操作减少内存往返；(2)自定义操作没有现成实现；(3)需要针对特定shape/dtype做特殊优化；(4)研究新算法需要快速prototype。用CUTLASS：需要极致性能且团队有C++/CUDA专家，通常是框架级的核心算子（如生产级的FlashAttention实现）。

**思考题3**（20分钟）：Triton的程序员模型最大的限制是什么？在什么情况下Triton写不出来，只能用CUDA？

> Triton的限制：(1) 无法直接使用warp-level原语（`__shfl_sync`, `__ballot_sync`等），一些需要warp内部通信的算法无法实现；(2) 无法精确控制shared memory bank的访问模式（只能间接通过数据布局影响）；(3) 无法使用CUDA stream/event的细粒度控制；(4) 对于需要动态内存分配或复杂控制流（如图遍历）的kernel，Triton的静态BLOCK大小限制使实现困难。

---

## 第三小时：Week 16 总结（60分钟）

**完成下面的填空：**

```
Week 16 核心知识地图：

1. Triton核心API：
   program_id：对应CUDA的___
   tl.arange：对应CUDA的___
   tl.load/store：作用是___（mask的用途：___）
   tl.dot：底层映射到___指令

2. 各kernel的并行模式：
   Vector Add：每个program处理___
   Softmax/RMSNorm：每个program处理___（原因：___）
   GEMM：每个program处理___（需要K维___）

3. GEMM优化：
   TFLOPS计算公式：___
   accumulator为什么用float32：___
   CUTLASS三层tile：___→___→___

4. Autotune机制：
   key参数的作用：___
   num_warps影响：___
   num_stages影响：___

5. Flash Attention核心：
   Online Softmax需要维护的两个变量：___和___
   rescale操作的公式：acc = acc × ___
   相比标准attention内存从O(___) → O(___)

本周最大收获：_______________

还没搞清楚的地方：_______________
```

---

## 下周预告
Week 17 进入Nsight Compute profiling和kernel优化实践：用NCU找到性能瓶颈，通过调参提升自己写的kernel性能，再阅读FlashInfer生产级attention代码
