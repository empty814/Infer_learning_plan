# Week 19 · 周一（9.29）：SGLang RadixCache精读 - radix tree操作详解

> 预计时间：60分钟｜类型：源码精读

## 快速回顾（5分钟）
**Q：SGLang的RadixCache和vLLM的APC（Automatic Prefix Caching）在数据结构上有什么根本区别？**

> vLLM APC用hash table：将token序列按block_size分段，每段计算hash，匹配粒度是block（16个token）。SGLang RadixCache用Radix Tree（压缩前缀树）：每条边存储一段token序列及其KV cache indices，支持任意长度前缀的精确匹配（token粒度）。Radix Tree的match操作能找到最长公共前缀，即使两个请求的前缀不按block对齐也能复用。

---

## 精读材料（25分钟）
- SGLang源码：`sglang/srt/mem_cache/radix_cache.py`
- 参考：[SGLang RadixAttention Blog](https://lmsys.org/blog/2024-01-17-sglang/)
- **重点阅读**：TreeNode类定义、`insert()`、`match_prefix()`、`evict()`三个核心方法

---

## 核心知识点（15分钟）

- **TreeNode结构**：
  - `children`：dict，first_token → child_node（子节点索引）
  - `token_ids`：该边上的token序列（一段tokens）
  - `kv_indices`：对应的KV cache物理位置
  - `ref_count`：引用计数（有活跃请求在使用则>0，不可evict）
  - `last_access_time`：LRU驱逐用
- **insert操作**：沿树匹配最长公共前缀 → 在分叉点split节点 → 创建新子节点存放剩余token_ids和新分配的kv_indices
- **match操作**：沿树匹配输入token序列 → 返回(matched_kv_indices, remaining_tokens)。matched部分跳过prefill，remaining部分需要计算
- **evict操作**：显存不足时，按LRU选择ref_count=0的叶节点 → 释放kv_indices → 删除节点 → 若父节点只剩一个子节点则合并（维护Radix Tree压缩特性）

---

## 小任务（10分钟）
手动模拟insert过程（用文字描述树结构变化）：

> 参考：
> - 初始：空树（只有root）
> - 插入A=[1,2,3,4,5]：root → 子节点edge=[1,2,3,4,5]
> - 插入B=[1,2,3,6,7]：匹配到[1,2,3]后分叉 → root → edge=[1,2,3] → 两子节点：edge=[4,5]和edge=[6,7]
> - 插入C=[1,2,8,9]：匹配到[1,2]后分叉 → root → edge=[1,2] → 三子节点：edge=[3]→{[4,5],[6,7]}，以及edge=[8,9]
> - 查询[1,2,3,4,10]：匹配到[1,2,3,4]（4个token的KV可复用），remaining=[10]需计算

---

## 自测（5分钟）
**问题1**：RadixCache的match操作时间复杂度是多少？为什么实际非常高效？

> O(n)其中n是查询序列长度，但实际上由于树的压缩特性（每条边存多个token），比较次数远小于n。更重要的是这个操作只涉及CPU内存访问（树结构在CPU上），不涉及GPU操作，延迟极低（微秒级）。相比之下，若没有prefix cache，每次都要在GPU上跑完整prefill，那是毫秒到秒级的计算。

**问题2**：ref_count的作用是什么？什么时候增加/减少？

> ref_count记录有多少正在执行的序列依赖该节点的KV cache。当新请求match到某节点时ref_count+1（表示该请求正在使用这些cached KV）。请求完成或被抢占时ref_count-1。evict只能删除ref_count=0的节点，防止正在使用的KV cache被意外释放导致计算错误。

---

## 明日预告
明天学习SGLang的Overlap Scheduling机制，理解如何在GPU执行当前batch时，CPU异步准备下一个batch以消除GPU idle时间

