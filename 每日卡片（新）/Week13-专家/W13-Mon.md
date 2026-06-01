# Week 13 · 周一（8.18）：RadixAttention - Radix Tree管理Prefix Cache

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：Chunked Prefill的主要代价是什么？vLLM中控制它的参数是什么？**

> 主要代价是TTFT增大（完整prefill被拆分到多个iteration中完成，中间穿插decode处理）。vLLM用 `--enable-chunked-prefill` 开启，`--max-num-batched-tokens` 控制每个iteration的最大token总数（即chunk大小上限）。

---

## 精读材料（25分钟）
- 论文：*SGLang: Efficient Execution of Structured Language Model Programs* (Zheng et al., 2024)
- 参考：https://arxiv.org/abs/2312.07104
- **只读 Section 3 (RadixAttention)** 和 SGLang博客：https://lmsys.org/blog/2024-01-17-sglang/
- 重点关注：radix tree的数据结构、新请求如何做前缀匹配、与vLLM prefix caching的对比

---

## 核心知识点（15分钟）

- **Radix tree（基数树）**：一种压缩的前缀树，每个节点存储一段token序列的KV Cache，共享前缀的路径合并
- **KV Cache节点**：树中每个节点对应一段连续tokens的KV Cache，存储在GPU显存中
- **前缀匹配过程**：新请求的token序列从根节点开始逐节点匹配，找到最长公共前缀 → 匹配部分的KV直接复用，只对不匹配的后缀做prefill
- **比固定prefix caching灵活**：支持任意粒度的前缀共享（多轮对话历史、不同长度的few-shot、动态变化的system prompt）
- **LRU淘汰**：显存不足时，按LRU策略淘汰最久未被引用的叶子节点

---

## 小任务（10分钟）
手动模拟：假设3个请求的token序列分别为：
- 请求A：[1,2,3,4,5]
- 请求B：[1,2,3,6,7]
- 请求C：[1,2,8,9]

用文字描述radix tree最终的结构：根节点下有几个子节点？各自存储什么token序列？

> 参考答案：root → [1,2]（公共前缀）→ 三个子节点：[3]→[4,5]和[6,7]，以及[8,9]。三个请求共享前缀[1,2]的KV，A和B额外共享[3]的KV。

---

## 自测（5分钟）
**问题1**：RadixAttention用radix tree存储KV Cache，树的每个节点代表什么？

> 每个节点代表一段连续token序列对应的KV Cache。例如一个节点可能存储tokens [A,B,C] 对应的所有layer的Key和Value张量。节点之间的父子关系表示token序列的前缀-后缀关系。

**问题2**：RadixAttention比vLLM的prefix caching灵活在哪里？

> vLLM的prefix caching主要针对固定system prompt（一级缓存）。RadixAttention支持任意粒度的前缀共享：不同请求可以在不同位置分叉（如多轮对话中前3轮相同第4轮不同），且能自动发现任意请求间的公共前缀，无需预先指定。

---

## 明日预告
明天实测多轮对话场景下RadixAttention的prefix cache命中率和TTFT改善效果
