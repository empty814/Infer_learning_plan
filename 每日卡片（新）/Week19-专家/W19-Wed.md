# Week 19 · 周三（10.1）：Prefix Caching完整端到端trace

> 预计时间：60分钟｜类型：源码精读 + 代码追踪

## 快速回顾（5分钟）
**Q：为什么Overlap Scheduling和Chunked Prefill是天然配合的？**

> Chunked Prefill将长prompt分成多个小chunk穿插在decode batch中执行。每个chunk的准备工作（确定chunk大小、构建输入）可以在前一个decode batch执行时完成。而且chunked prefill的每个step时间比较稳定（decode tokens + 一个chunk），使得CPU有可预测的时间窗口来准备下一步。两者结合实现GPU利用率和端到端延迟的双重优化。

---

## 精读材料（25分钟）
- 选择追踪的feature：**Prefix Caching（自动前缀复用）**
- 涉及文件（vLLM视角）：`api_server.py` → `llm_engine.py` → `scheduler.py` → `block_manager.py` → `model_runner.py` → attention backend
- **追踪目标**：一个命中prefix cache的请求，从进入API到GPU执行，每层发生了什么？哪些token被跳过了prefill？

---

## 核心知识点（15分钟）

- **Hash-based Prefix Cache（vLLM）**：将token序列按block_size分段，每段计算hash（依赖前面所有内容的chain hash），匹配则复用physical block
- **请求接入时**：tokenize → 按block分段 → 计算每段hash → 查找cached block → 确定cached_len（可复用的token数）
- **Scheduler层**：can_allocate()只检查未cached部分需要的block数；allocate()只分配新block，cached blocks通过引用获取；构建SchedulerOutputs标记每个seq的computed_block_nums
- **ModelRunner层**：input_tokens只包含未cached的部分（prompt_tokens[cached_len:]）；positions从cached_len开始编号（保证positional encoding正确）；attn_metadata.seq_lens = total_len（含cached），确保attention范围正确
- **Attention层**：Q只有未cached部分的token；K/V为新计算部分（连续内存）+ cached部分（从paged cache通过block_tables索引读取）；新计算的K/V写入新分配的blocks

---

## 小任务（10分钟）
追踪一个具体请求（文字描述各层关键变量值）：

```
请求：prompt = "You are helpful.\nUser: Hi\nAssistant:"
假设已有相同system prompt的请求缓存了前32个token（2个blocks）

请求接入层：
  total_tokens = 48
  cached_len = 32（hash匹配到前2个block）
  需要计算的tokens = tokens[32:] = 16个

Scheduler层：
  only allocate 1 new block（16个token恰好1个block）
  cached_blocks = [p3, p7]（之前缓存的physical block id）

ModelRunner层：
  input_ids = [t32, t33, ..., t47]（长度16，非全部48）
  positions = [32, 33, ..., 47]（从32开始，非从0）
  attn_metadata.seq_lens = 48（全长，attention需要attend到全部history）
  block_tables = [[p3, p7, p_new]]（前两个是cached block，第三个是新分配的）

计算量节省：
  prefill从48 token降为16 token（节省67%的prefill计算量）
  TTFT显著降低
```

---

## 自测（5分钟）
**问题1**：prefix cache命中时，prefill的计算量减少了多少（以上面的例子为基础）？

> 本例中总prompt 48 token，缓存了32 token（67%），只需对剩余16 token做prefill。计算量：FFN部分从48次降为16次；attention部分，16个Q token attend到48个KV（其中32个从cache读取），计算量从O(48^2)降为O(16×48)。总prefill计算量约减少67%，TTFT对应降低。system prompt越长，缓存命中率越高，收益越显著。

**问题2**：如果cached block的内容被修改了（如system prompt变化一个字），如何处理？

> Hash机制天然处理这个问题。Hash是基于token内容chain式计算的，只要system prompt变了哪怕一个token，从该位置开始所有后续block的hash都会不同。查找时自然miss，不会错误复用。旧的cached blocks如果ref_count=0，会在LRU eviction时被清理。这是hash-based设计的优雅之处——正确性由hash保证，不需要额外的失效机制。

---

## 明日预告
明天做框架源码总结：制作vLLM vs SGLang完整对比表，分析各自工程tradeoff，并了解如何向这两个开源项目贡献代码

