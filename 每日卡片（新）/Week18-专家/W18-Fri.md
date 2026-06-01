# Week 18 · 周五（9.26）：vLLM Attention Backend精读 - prefill/decode两条路径

> 预计时间：60分钟｜类型：源码精读

## 快速回顾（5分钟）
**Q：reshape_and_cache操作发生在attention计算之前还是之后？为什么？**

> 发生在attention计算之前。因为在chunked prefill场景下，当前chunk可能需要attend到之前chunk已写入cache的KV。如果先计算attention再写cache，就无法利用之前的cache内容。对于纯decode，写入的是新token的slot，而attention读取的是历史KV（不同位置），顺序不影响正确性，但统一放在前面保持一致性。

---

## 精读材料（25分钟）
- vLLM源码：`vllm/attention/backends/`目录
- **重点文件**：`flash_attn.py`（FlashAttention backend）或`flashinfer.py`
- **接口定义**：`vllm/attention/backends/abstract.py`
- 关注：`forward()`主流程，prefill和decode的两条分支，cu_seqlens的构建方式

---

## 核心知识点（15分钟）

- **AttentionBackend抽象接口**：`forward(query, key, value, kv_cache, attn_metadata) → output`，屏蔽底层实现差异
- **attn_metadata核心字段**：seq_lens（总长度含cache）、block_tables（decode专用）、slot_mapping（KV写入位置）、num_prefill_tokens/num_decode_tokens
- **Prefill路径**：调用`flash_attn_varlen_func()`，Q/K/V均为当前chunk的token，cu_seqlens标记各seq边界，做标准causal attention
- **Decode路径**：调用`flash_attn_with_kvcache()`或paged_attention kernel，Q是新token，K/V从paged cache通过block_tables索引读取
- **KV Cache写入**：在attention forward开始前，先调用`reshape_and_cache(key, value, kv_cache, slot_mapping)`，把新计算的K/V写入指定位置
- **cu_seqlens**：cumulative sequence lengths数组（长度batch_size+1），如3个seq长度[5,3,7] → cu_seqlens=[0,5,8,15]，确保causal mask只在序列内部生效

---

## 小任务（10分钟）
理解forward()的主流程结构（文字描述，对照源码思考每步的必要性）：

```
Step 1: reshape_and_cache(key, value, kv_cache, slot_mapping)
        → 把新K/V写入cache的正确位置（必须先做，chunked prefill依赖它）

Step 2: if num_prefill_tokens > 0:
            flash_attn_varlen_func(q_prefill, k_prefill, v_prefill, cu_seqlens, causal=True)
        → 对prefill部分做标准FlashAttention（连续内存，高效）

Step 3: if num_decode_tokens > 0:
            flash_attn_with_kvcache(q_decode, kv_cache, block_table, cache_seqlens)
        → 对decode部分做paged attention（非连续cache，需要block_table索引）

Step 4: concat prefill_output 和 decode_output → 返回
```

---

## 自测（5分钟）
**问题1**：为什么prefill不使用paged KV cache做attention？

> Prefill时所有prompt token的K/V是刚刚计算出来的，在连续的tensor中。直接用这些连续K/V做FlashAttention效率最高（利用连续内存的高带宽）。虽然这些K/V之后会被写入paged cache供decode使用，但attention计算本身不需要从cache读。只有decode时，历史K/V已经散布在不同physical block中，才需要paged attention来索引。

**问题2**：cu_seqlens在flash_attn_varlen_func中的作用是什么？

> cu_seqlens是cumulative sequence lengths数组（长度batch_size+1），标记拼接后token序列中各独立序列的起止位置。FlashAttention通过cu_seqlens知道哪些token属于同一个序列，确保causal mask只在序列内部生效（不同序列间不会互相attend）。这样可以把variable-length的batch拼成一个长序列高效计算，避免padding带来的计算浪费。

---

## 明日预告
明天是本周的综合实操日：精读Speculative Decoding实现 + SGLang架构走读 + vLLM vs SGLang对比整理，建议预留3小时

