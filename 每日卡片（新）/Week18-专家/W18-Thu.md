# Week 18 · 周四（9.25）：vLLM ModelRunner精读 - prefill与decode执行路径

> 预计时间：60分钟｜类型：源码精读

## 快速回顾（5分钟）
**Q：block_tables tensor的shape和含义是什么？**

> shape = [num_seqs, max_num_blocks_per_seq]。每一行对应一个正在decode的序列，每一列是该序列第i个logical block对应的physical block编号。Attention kernel通过block_tables[seq_idx][block_idx]找到KV cache在全局tensor中的位置。对于prefill序列不使用block_tables（KV刚计算出来在连续内存中），而是使用causal mask做标准attention。

---

## 精读材料（25分钟）
- vLLM源码：`vllm/worker/model_runner.py`
- **重点关注方法**：`execute_model()`（主流程）、`prepare_model_input()`（输入构建）、`_prepare_model_input_tensors()`（tensor细节）
- 理解：prefill和decode如何在同一个forward中共存（chunked prefill），attn_metadata的核心字段含义

---

## 核心知识点（15分钟）

- **Prefill执行**：input_tokens = 完整prompt所有token（或当前chunk），positions = [0, 1, ..., n-1]，构造causal mask，一次前向计算所有位置KV并写入cache
- **Decode执行**：input_tokens = 仅最新一个token（长度为1），positions = [n]，通过block_tables索引已缓存KV，只计算1个query对所有历史KV的attention
- **prepare_model_input()**：根据SchedulerOutputs构建InputMetadata，包含input_ids、positions、attn_metadata等
- **attn_metadata核心字段**：
  - `seq_lens`：每个seq的总长度（含cached tokens）
  - `block_tables`：physical block映射（decode专用）
  - `slot_mapping`：新KV写入位置
  - `num_prefill_tokens / num_decode_tokens`：区分两种token
- **Chunked Prefill混合batch**：同一batch中既有prefill tokens又有decode tokens，attn_metadata分段标记各自边界，总输入长度 = 所有prefill chunk tokens + 所有decode tokens之和

---

## 小任务（10分钟）
对比prefill和decode输入构建的差异，填写表格：

| 字段 | Prefill（prompt=10 token） | Decode（历史20 token，生成第21个） |
|------|--------------------------|----------------------------------|
| input_tokens | [t0..t9] (长度10) | [t20] (长度1) |
| positions | [0..9] | [20] |
| seq_lens | 10 | 21 |
| block_tables | 不使用（或空） | [[p0, p1]] |
| slot_mapping | [0..9对应的slot] | [slot for t20] |

---

## 自测（5分钟）
**问题1**：为什么decode时只输入最后一个token而不是全部历史token？

> 因为Transformer是自回归的，之前token的KV已经计算并缓存在KV cache中。Attention计算只需要当前token的Query与所有历史Key做点积，而历史K/V直接从cache读取。只输入最后一个token意味着只需过一遍模型得到该位置的hidden state，将计算量从O(n)降为O(1)（每个新token）。

**问题2**：Chunked Prefill有什么好处？为什么不一次做完整个prefill？

> 好处：(1)避免长prompt的prefill独占GPU太久导致decode请求饥饿（decode延迟敏感，10ms级别）；(2)让GPU利用率更稳定——纯decode batch计算量小GPU利用率低，混入prefill chunk填满计算能力；(3)避免单次prefill的显存peak过高。代价是prefill的总时间变长（分多次完成），但换来了更稳定的TPOT（Time Per Output Token）。

---

## 明日预告
明天精读vLLM Attention Backend层，理解flash_attn等底层库如何根据attn_metadata完成实际的prefill/decode attention计算，以及KV cache写入的时机

