# Week 9 · 周四（7.24）：FlashInfer——工业级Attention Kernel库

> 预计时间：60分钟｜类型：概念+实操入门

## 今日目标
了解FlashInfer的定位和核心API，理解它与FlashAttention的区别，掌握基本使用方式

---

## 快速回顾（5分钟）

**问题**：MLA的KV Cache存储的是什么？为什么说GQA是"硬压缩"而MLA是"软压缩"？

> MLA存储每token的低维latent向量c_t（如512+64=576维），而不是K和V（原本需要32768维）。GQA是硬压缩——直接减少KV head数量，组内Q heads共享完全相同的KV，信息损失不可恢复。MLA是软压缩——通过learned低秩投影，latent可以恢复出不同head的K/V（W_up对每个head有不同输出行），保留了head间的差异性。

---

## 精读材料（20分钟）

- FlashInfer官方文档：https://docs.flashinfer.ai/
- **只需读**：Getting Started（安装方式）+ Quick Start（核心API示例）+ KV Cache支持说明
- 重点关注：FlashInfer与FlashAttention的主要区别？PagedKVCache是什么，为什么serving系统需要它？

---

## 核心知识点（15分钟）

- **FlashInfer的定位**：专为LLM serving优化的attention kernel库（vs FlashAttention主要面向训练）；支持decode阶段、PagedKVCache、动态batch、多种KV layout
- **核心API**：
  - `single_decode_with_kv_cache(q, kv_cache)`：单请求decode attention
  - `BatchDecodeWithPagedKVCacheWrapper`：批量paged attention（serving系统主要接口）
  - `single_prefill_with_kv_cache(q, k, v)`：单请求prefill
- **KV Layout**：NHD = (seq_len, num_heads, head_dim)（默认，对PagedKV友好）；HND = (num_heads, seq_len, head_dim)（单head遍历更高效）
- **PagedKVCache的必要性**：serving中不同请求序列长度不同且动态变化，连续存储需预分配最大长度（浪费），PagedKV按固定大小的page按需分配，类似OS虚拟内存，减少碎片
- **安装要求**：CUDA 12+，`pip install flashinfer-python`

---

## 小任务（10分钟）

**阅读并理解以下代码片段**（不需要运行，理解每一步的含义）：

```python
import torch
import flashinfer

num_heads, head_dim, seq_len = 32, 128, 2048

# Decode: q只有1个token
q = torch.randn(num_heads, head_dim, dtype=torch.float16, device="cuda")

# KV cache: NHD layout (seq_len, num_heads, head_dim)
k_cache = torch.randn(seq_len, num_heads, head_dim, dtype=torch.float16, device="cuda")
v_cache = torch.randn(seq_len, num_heads, head_dim, dtype=torch.float16, device="cuda")
kv_cache = torch.stack([k_cache, v_cache], dim=0)  # (2, seq_len, num_heads, head_dim)

# FlashInfer decode attention
output = flashinfer.single_decode_with_kv_cache(q, kv_cache)
# output.shape = (num_heads, head_dim)
```

思考：q的shape为什么是(num_heads, head_dim)而不是(1, num_heads, head_dim)？kv_cache的第一个维度为什么是2？

> q是decode时的单个token，已经去掉了seq_len维度。kv_cache的维度2代表K和V（index 0是K，index 1是V），因为FlashInfer需要同时访问两者。

---

## 自测（5分钟）

**问题1**：FlashInfer和FlashAttention的主要区别和各自适用场景是什么？

> FlashAttention主要优化训练场景中的prefill attention（长序列Q和KV），集成在PyTorch中，API简洁。FlashInfer主要优化LLM serving场景，特别是decode阶段（Q只有1个token）和批量推理，原生支持PagedKVCache、动态batch等serving必需功能。两者互补，实际系统中可同时使用（prefill用FA，decode用FlashInfer）。

**问题2**：为什么serving系统需要PagedKVCache而训练系统不需要？

> 训练时序列长度固定（pre-padding到相同长度），可以预分配连续内存。Serving时不同请求的序列长度不同且动态变化（每步生成一个新token），连续存储需要预分配最大长度（严重浪费）。PagedKVCache按需分配固定大小的page，大幅减少内存碎片，是serving系统的必需功能。

---

## 明日预告
明天做注意力优化的完整总结，梳理从标准Attention到FlashInfer的技术演进，理清各方案的适用场景。
