# Week 13 · 周三（8.20）：Disaggregated Inference - Prefill-Decode分离动机

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：RadixAttention的match操作的时间复杂度是多少？为什么高效？**

> O(n)其中n是查询序列长度，实际由于树的压缩特性比较次数更少。更重要的是这个操作只涉及CPU内存访问（树结构在CPU上），延迟极低（微秒级），远小于不用cache时在GPU上跑prefill的毫秒级开销。

---

## 精读材料（25分钟）
- 论文：*DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving* (Zhong et al., OSDI 2024)
- 参考：https://arxiv.org/abs/2401.09670
- **只读 Abstract + Section 1 (Introduction) + Section 2 (Background and Motivation)**
- 重点关注：Prefill和Decode的计算特征差异、混合部署为什么效率低

---

## 核心知识点（15分钟）

- **Prefill特征**：compute-bound，计算强度高（大量矩阵乘法），需要高FLOPS的GPU，GPU计算单元利用率高
- **Decode特征**：memory-bound，每次只生成1个token，计算量小但需要读取整个KV Cache，瓶颈在显存带宽
- **混合部署的问题**：为满足prefill需要高算力GPU，但decode用不满这些算力；为满足decode需要大带宽，但prefill不需要那么多带宽——两种操作总有一部分资源在"空等"
- **分离部署好处**：Prefill集群用高算力GPU（如H100 SXM），Decode集群用性价比更高的硬件；各自独立扩缩容
- **代价**：需要网络传输KV Cache（从Prefill节点到Decode节点），引入网络延迟

---

## 小任务（10分钟）
判断Prefill和Decode在Roofline模型中的位置（文字描述即可）：

给定A100的ridge point ≈ 156 FLOP/Byte：
- Prefill（batch=32, seq=2048）：计算强度 >> 156，位于 **屋顶（compute-bound）**
- Decode（batch=1, 生成1 token）：计算强度 << 156，位于 **斜坡（memory-bound）**

> 这正是分离部署的理论依据：两种操作需要完全不同的"理想硬件"。

---

## 自测（5分钟）
**问题1**：为什么说Prefill是compute-bound而Decode是memory-bound？

> Prefill需要对所有输入tokens做完整attention计算，计算强度远超硬件的算力/带宽平衡点，GPU计算单元是瓶颈。Decode每次只生成1个token，计算量极小，但需要读取所有历史tokens的KV Cache来做attention，显存带宽是瓶颈。

**问题2**：Disaggregated Inference的主要代价是什么？

> 主要代价是KV Cache的网络传输延迟。Prefill节点算完KV Cache后需要通过网络发送给Decode节点，引入额外延迟（取决于KV Cache大小和网络带宽）。对于长序列或网络带宽不足的情况，这个传输延迟可能成为瓶颈。

---

## 明日预告
明天学习Mooncake的KV Cache中心化存储方案——不把KV Cache存在GPU本地会怎样
