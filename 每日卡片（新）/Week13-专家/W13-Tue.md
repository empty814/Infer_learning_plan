# Week 13 · 周二（8.19）：RadixAttention实测 - 多轮对话Cache命中率

> 预计时间：60分钟｜类型：概念深化

## 快速回顾（5分钟）
**Q：当一个新请求到达时，RadixAttention如何决定哪些部分需要做prefill？**

> 将新请求的完整token序列从radix tree的根节点开始逐节点匹配，直到无法继续匹配（找到最长公共前缀）。匹配到的前缀部分直接复用已存储的KV Cache，只有不匹配的后缀部分需要做prefill计算。

---

## 精读材料（20分钟）
- SGLang源码：`sglang/srt/mem_cache/radix_cache.py`（如有环境）
- 备选：阅读SGLang博客文章中关于多轮对话cache命中率的分析部分
- 参考：https://lmsys.org/blog/2024-01-17-sglang/
- **重点理解**：多轮对话中每轮的输入是前N-1轮完整历史+新消息，随轮次增加cache命中率如何变化

---

## 核心知识点（15分钟）

- **多轮对话的prefix特点**：第N轮的输入 = 前N-1轮的完整对话历史 + 第N轮的用户消息，与第N-1轮共享大量前缀
- **理想cache hit**：第N轮只需prefill新增的用户消息tokens（前面的历史全部cache命中）
- **Cache hit rate计算**：matched_prefix_tokens / total_input_tokens × 100%
- **TTFT改善**：有cache时TTFT ≈ prefill(新增tokens)的时间；无cache时TTFT ≈ prefill(全部历史+新增tokens)
- **随轮次增加**：cache的收益越来越大（历史越长，复用比例越高）

---

## 小任务（10分钟）
手算：在10轮对话中，假设每轮用户消息约100 tokens，助手回复约200 tokens，计算第10轮的cache hit rate：

- 第10轮总输入 tokens = 9×(100+200) + 100 = ___
- 前9轮历史（可复用）= ___
- Cache hit rate = ___

> 参考答案：总输入 = 2800 tokens，可复用 = 2700 tokens，hit rate ≈ 96.4%。

---

## 自测（5分钟）
**问题1**：在10轮对话的第10轮，理想情况下cache hit rate应该是多少？（用上面的假设计算）

> ≈ 2700/2800 ≈ 96.4%，随对话轮数增加，hit rate趋近于100%。

**问题2**：什么情况下RadixAttention的cache命中率会很低？

> (1) 请求之间没有共同前缀；(2) 显存有限导致缓存被频繁淘汰（并发用户太多时旧缓存被新请求的KV挤掉）；(3) 用户每次修改了对话历史的早期部分，导致前缀完全变化。

---

## 明日预告
明天学习Disaggregated Inference——为什么要把Prefill和Decode分离部署到不同硬件
