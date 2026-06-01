# Week 3 · 周四（6.12）：SGLang架构与RadixAttention

> 预计时间：60分钟｜类型：框架学习

## 今日目标
能说出SGLang与vLLM的核心架构差异，理解RadixAttention的设计思想和适用场景。

---

## 快速回顾（5分钟）

**问题**：vLLM的PagedAttention用什么数据结构管理KV Cache？Continuous Batching解决什么问题？
> PagedAttention将KV Cache切分为固定大小的block，按需分配，类似OS分页，消除显存碎片，利用率接近100%。Continuous Batching在iteration级别调度请求，请求完成后立即替换新请求，避免GPU等待，吞吐提升2-5倍。

---

## 精读材料（25分钟）

- SGLang官方博客：https://lmsys.org/blog/2024-01-17-sglang/
- SGLang GitHub README：https://github.com/sgl-project/sglang
- **只读博客中 RadixAttention 相关章节**（约3-4屏），不需要看代码实现细节
- 重点关注：RadixAttention用什么数据结构，比vLLM的prefix caching优在哪里

---

## 核心知识点（15分钟）

- **RadixAttention**：用基数树（Radix Tree）管理所有请求的KV Cache前缀，自动发现和复用共享前缀，无需用户手动指定；支持最长前缀匹配（LPM），粒度比vLLM细
- **FlashInfer后端**：SGLang默认使用FlashInfer作为attention计算后端，性能优于通用实现，支持各种稀疏attention模式
- **Overlap Scheduling**：计算与调度重叠执行，减少CPU-GPU同步等待，提升GPU利用率
- **Constrained Decoding**：内置JSON schema/正则表达式约束，用FSM（有限状态机）在每步decode时限制合法token集合，保证输出100%符合格式
- **SGLang更优的场景**：多轮对话/共享前缀（RAG/system prompt复用）、结构化输出、极高吞吐批处理

---

## 小任务（10分钟）

**分析prefix复用场景**：假设一个RAG应用，所有请求都以相同的1000 token system prompt开头，然后是不同的用户问题。

使用vLLM时，每个新请求需要prefill多少token？使用SGLang的RadixAttention后，第二个及以后的请求需要prefill多少token（假设system prompt已缓存）？

> 参考答案：vLLM（无prefix cache）：每请求需prefill 1000 + 用户问题长度（假设50 token）= 1050 token。SGLang（RadixAttention命中）：只需prefill 50 token（用户问题部分），system prompt的KV Cache直接复用。对于1000个并发请求，prefill计算量减少约95%，TTFT显著降低。

---

## 自测（5分钟）

**问题1**：RadixAttention和vLLM的prefix caching有何本质区别？
> vLLM的prefix caching需要hash匹配完整block，是被动缓存策略；RadixAttention用Radix Tree主动管理所有历史请求的KV Cache，支持最长前缀匹配（LPM），粒度更细、复用率更高。多轮对话中即使前缀不完全相同，RadixAttention也能复用最长公共前缀部分。

**问题2**：什么是Constrained Decoding？它解决什么工程问题？
> Constrained Decoding在每步decode时根据FSM（有限状态机）当前状态计算合法的下一个token集合，将非法token的logit设为负无穷。解决了LLM输出格式不可控的工程问题——保证输出100%符合JSON/正则等格式要求，无需后处理或重试。

---

## 明日预告
明天学习TensorRT-LLM："先编译再运行"的两阶段流程，以及它与vLLM/SGLang的本质区别。
