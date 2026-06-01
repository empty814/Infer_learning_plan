# Week 13 · 周四（8.21）：Mooncake - KV Cache中心化存储

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：混合部署Prefill和Decode时，GPU利用率为什么都不高？**

> Prefill期间GPU算力被充分利用但显存带宽闲置；Decode期间显存带宽被充分利用但GPU算力严重闲置。两种操作交替执行时，硬件总是有一部分资源在"空等"。

---

## 精读材料（25分钟）
- 论文：*Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving* (月之暗面, 2024)
- 参考：https://arxiv.org/abs/2407.00079
- **只读 Abstract + Section 1 + Section 3 (System Design Overview)**
- 重点关注：KV Cache中心化存储的架构设计、与DistServe的核心区别、面临的挑战

---

## 核心知识点（15分钟）

- **KVCache-centric设计**：将KV Cache视为系统的核心资源，独立于计算节点存储和管理
- **架构**：Prefill节点计算KV → 写入分布式KV Cache存储 → Decode节点从存储读取KV → 执行attention
- **跨节点共享优势**：多个Decode节点可共享同一份KV Cache（类似RadixAttention但跨机器）
- **突破单卡限制**：KV Cache总量不受单个GPU显存限制，理论上可支持任意长的上下文
- **核心挑战**：网络延迟（每个decode step都要从存储拉KV）、带宽（大量KV的传输）、一致性

---

## 小任务（10分钟）
估算一次KV Cache传输的开销：

7B模型、上下文4K tokens的KV Cache大小（FP16，32层，128 head_dim，32 heads）：
- KV大小 = 2(K+V) × 32 × 4096 × 32 × 128 × 2B = ___

如果用RDMA（200Gbps = 25 GB/s）传输，需要多少时间：
- 传输时间 = ___ / 25 GB/s = ___

> 参考：KV大小 = 2 × 32 × 4096 × 32 × 128 × 2 ≈ 2.1 GB，传输时间 ≈ 84ms。这是相当显著的延迟，需要通过流水线和预取来隐藏。

---

## 自测（5分钟）
**问题1**：Mooncake为什么把KV Cache存在分布式存储而不是GPU本地？

> 三个原因：(1)解耦存储和计算——Prefill和Decode节点可独立扩缩容；(2)跨节点共享——共享前缀时KV只需存一份；(3)突破容量限制——分布式存储可支撑更大的KV Cache池，支持更多并发和更长上下文。

**问题2**：Mooncake和DistServe/Splitwise的主要区别是什么？

> DistServe/Splitwise是Prefill-Decode分离但KV Cache通过点对点传输（Prefill节点直接发送给指定的Decode节点）。Mooncake更进一步——KV Cache存在中心化的分布式存储系统中，任何节点都可以读写，实现了完全解耦和灵活共享。

---

## 明日预告
明天总结调度系统的技术演进线——从Static Batching到Disaggregated Inference的完整脉络
