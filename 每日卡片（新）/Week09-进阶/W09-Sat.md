# Week 9 · 周六（7.26）：注意力优化——综合实操

> 预计时间：180分钟｜类型：综合实操

## 今日目标
- 完成FlashInfer的API实操（如有GPU）或深度代码阅读
- 画出attention优化完整技术演进图（带时间线、解决问题、效果数字）
- 完成注意力优化速查表
- 手推Online Softmax三块合并验证

---

## 第一小时（60分钟）

### 任务1：FlashInfer代码实操（如有GPU）或代码阅读（40分钟）

**安装（如有GPU）**：
```bash
pip install flashinfer-python
```

**实验1：single_decode_with_kv_cache基本使用**
```python
import torch
import flashinfer

# 参数设置
num_heads = 32
head_dim = 128
seq_len = 2048

q = torch.randn(num_heads, head_dim, dtype=torch.float16, device="cuda")
k_cache = torch.randn(seq_len, num_heads, head_dim, dtype=torch.float16, device="cuda")
v_cache = torch.randn(seq_len, num_heads, head_dim, dtype=torch.float16, device="cuda")
kv_cache = torch.stack([k_cache, v_cache], dim=0)

output_fi = flashinfer.single_decode_with_kv_cache(q, kv_cache)
print(f"FlashInfer output shape: {output_fi.shape}")
```

**实验2：与手写标准attention对比验证正确性**
```python
# 手写标准attention
scores = torch.einsum("hd,nhd->hn", q.float(), k_cache.float()) / (head_dim ** 0.5)
attn_weights = torch.softmax(scores, dim=-1)
ref_output = torch.einsum("hn,nhd->hd", attn_weights, v_cache.float())

diff = (output_fi.float() - ref_output).abs().max()
print(f"Max absolute diff (FlashInfer vs ref): {diff.item():.6f}")
# 应该 < 1e-2 (FP16精度范围内)
```

**实验3：不同seq_len的性能对比**
```python
import time

seq_lens = [512, 1024, 2048, 4096, 8192]
results = []

for sl in seq_lens:
    q_test = torch.randn(32, 128, dtype=torch.float16, device="cuda")
    kv_test = torch.randn(2, sl, 32, 128, dtype=torch.float16, device="cuda")

    # Warmup
    for _ in range(5):
        _ = flashinfer.single_decode_with_kv_cache(q_test, kv_test)
    torch.cuda.synchronize()

    # Timing
    start = time.time()
    for _ in range(100):
        out = flashinfer.single_decode_with_kv_cache(q_test, kv_test)
    torch.cuda.synchronize()
    t = (time.time() - start) / 100

    results.append((sl, t*1000))
    print(f"seq_len={sl}: {t*1000:.3f}ms per decode")
```

记录结果表格：
| seq_len | FlashInfer延迟(ms) | 理论HBM读写量(MB) |
|---------|-------------------|-----------------|
| 512 | | |
| 2048 | | |
| 8192 | | |

**如果没有GPU**：阅读FlashInfer GitHub的示例代码，理解PagedKVCacheWrapper的用法，记录理解要点。

### 任务2：Online Softmax三块合并验证（20分钟）

**扩展验证**：x = [2, 4, 1, 5, 3]，分成三块 A=[2,4]，B=[1,5]，C=[3]

**逐步合并**：
1. Block A：m_A=4, l_A=e^{-2}+e^0=0.135+1=1.135
2. Block B：m_B=5, l_B=e^{-4}+e^0=0.018+1=1.018
3. 合并AB：m_AB=max(4,5)=5, l_AB=e^{4-5}×1.135 + e^{5-5}×1.018 = 0.368×1.135+1×1.018 = 0.418+1.018 = 1.436
4. Block C：m_C=3, l_C=e^0=1.0
5. 合并ABC：m=max(5,3)=5, l=e^{5-5}×1.436 + e^{3-5}×1.0 = 1.436 + 0.135×1.0 = 1.571

**直接验证**：softmax([2,4,1,5,3])的分母（以m=5为基准）= e^{-3}+e^{-1}+e^{-4}+e^0+e^{-2} = 0.050+0.368+0.018+1+0.135 = 1.571 ✓

---

## 第二小时（60分钟）

### 任务3：注意力优化完整技术演进图（40分钟）

画出以下结构的详细技术演进图（ASCII艺术或手绘后描述）：

```
时间线：2017 ─────────────── 2022 ──── 2023 ──── 2024
         │                    │         │         │
         ↓                    ↓         ↓         ↓
   标准Attention           FA v1      FA v2    FA v3+FlashDecoding+MLA+FlashInfer

优化层次：
┌─────────────────────────────────────────────────────────────────────┐
│ 架构层面  │ MLA (2024, DeepSeek-V2) │ 57x KV Cache压缩              │
│          │ GQA (2023, LLaMA-2)    │ G倍KV Cache压缩               │
├──────────┼──────────────────────────────────────────────────────────┤
│ Kernel层 │ FA v1 (2022)           │ IO: O(N²)→O(N²d²/M), ~7x     │
│          │ FA v2 (2023)           │ 利用率25%→73%, 2x speed        │
│          │ FA v3 (2024)           │ H100专用, TMA+WGMMA+FP8        │
│          │ Flash Decoding (2023)  │ Decode专用, split-K            │
│          │ FlashInfer (2023-2024) │ Serving集成, PagedKV           │
├──────────┼──────────────────────────────────────────────────────────┤
│ 算法层面 │ Online Softmax (2018)  │ 一次pass完成softmax            │
│          │ Recomputation          │ 用计算换内存                   │
└──────────┴──────────────────────────────────────────────────────────┘

各方法适用的推理阶段：
Prefill：FA v1/v2/v3
Decode：Flash Decoding + FlashInfer
全阶段（训练时）：MLA/GQA架构设计
```

### 任务4：注意力优化综合问答（20分钟）

**闭卷回答**（先不看笔记，写完再对照）：

Q1：用5句话解释FlashAttention v1的工作原理，包括：为什么需要它、核心trick、关键限制、IO复杂度、适用场景

> 参考：标准attention必须将N×N的attention矩阵写入HBM（SRAM放不下），造成O(N²)的IO瓶颈（memory-bound）。FA v1通过tiling将Q/K/V分成blocks，每次只将一个Q block和一个KV block加载到SRAM，在SRAM内完成局部attention计算（用online softmax维护正确的全局统计量），局部S矩阵不写回HBM。反向传播需要重计算（recomputation）来恢复S和P，因为前向时没有存储。IO降到O(N²d²/M)，约7x IO减少。主要加速prefill/训练阶段。

Q2：Flash Decoding的split-K是什么？为什么标准FA在decode时需要它？

> Decode时Q只有1个token，FA的外循环（遍历Q block）只有1次，总并行度 = batch×num_heads（约32-128），远小于GPU SM数（108）。Flash Decoding将KV的seq_len维度切成k_splits段，每段用一个独立的thread block计算partial attention，最后reduce合并（用online softmax合并公式）。并行度提升到batch×heads×k_splits（如512），充分利用GPU。

---

## 第三小时（60分钟）

### 任务5：注意力优化思维导图（30分钟）

画出以"Attention优化"为中心的完整思维导图，四个分支：

**分支1：计算优化（FA系列）**
- FA v1：Tiling + Online Softmax，IO O(N²d²/M)
- FA v2：循环重排，非matmul FLOPs减少，warp并行
- FA v3：H100 Warp Specialization + FP8 + Pipelining

**分支2：解码优化**
- Flash Decoding：split-K，seq维度并行，online reduce
- 适用于：batch小、seq长的decode场景

**分支3：架构优化**
- GQA：减少KV head数，G倍压缩，需训练
- MLA：低秩latent，57x压缩，需从头训练
- MQA：GQA的极端情况，所有Q共享1组KV

**分支4：系统实现**
- FlashInfer：Decode专用kernel，PagedKV，动态batch
- vLLM PagedAttention：物理block管理，减少碎片
- Prefix Caching：跨请求复用prefix KV

每个分支标注：解决的问题 + 核心idea + 量化效果

### 任务6：自评与查漏补缺（30分钟）

对以下主题进行1-5分自评（5=完全掌握，能推导能应用）：

| 主题 | 自评 | 如果<3回看 |
|------|------|-----------|
| 标准Attention IO分析 | ? | W08-Mon |
| Tiling策略和block size计算 | ? | W08-Tue |
| Online Softmax推导 | ? | W08-Wed |
| FA IO复杂度推导 | ? | W08-Thu |
| FA v2的三大改进 | ? | W08-Fri |
| FA v3的硬件特化 | ? | W09-Mon |
| Flash Decoding的split-K | ? | W09-Mon |
| MLA原理和压缩比 | ? | W09-Tue/Wed |
| FlashInfer的定位和API | ? | W09-Thu |

对自评<3分的主题，花20分钟重新学习对应卡片的核心知识点部分。

---

## 完成检查
- [ ] FlashInfer single_decode实验（或代码阅读理解）
- [ ] 正确性验证（与手写attention对比）
- [ ] 不同seq_len的延迟测试（或理论计算）
- [ ] Online Softmax三块合并验证（数值计算）
- [ ] 技术演进图（时间线 + 优化层次 + 效果数字）
- [ ] 综合问答（FA v1原理 + Flash Decoding解释）
- [ ] 思维导图（四分支，各方法核心要素）
- [ ] 自评表格 + 对<3分主题的补课
