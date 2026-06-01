# Week 6 · 周三（7.2）：GQA：从架构层面减少KV Cache

> 预计时间：60分钟｜类型：论文精读

## 今日目标
能计算MHA、MQA、GQA三种架构的KV Cache大小差异，理解GQA作为精度与效率折中的设计逻辑。

---

## 快速回顾（5分钟）

**问题**：PagedAttention的Block Table有什么作用？Prefix Caching和Prefix Sharing有什么区别？
> Block Table维护Logical Block到Physical Block的映射，实现非连续物理存储和按需分配，显存利用率从~50%提升到>95%。Prefix Sharing是同批次内多请求共享相同前缀的Physical Blocks；Prefix Caching是跨批次复用，已完成请求的KV Blocks留下来给后续请求命中。

---

## 精读材料（20分钟）

- GQA论文：https://arxiv.org/abs/2305.13245
- **只读 Abstract + Section 2（Background）和 Section 3（GQA Method）**，约4页
- 重点关注：MHA/MQA/GQA的定义，以及从MHA checkpoint转换为GQA的方法

---

## 核心知识点（15分钟）

- **MHA（Multi-Head Attention）**：Q/K/V heads数量相同（如32）；KV Cache最大；原始Transformer设计
- **MQA（Multi-Query Attention）**：所有Q heads共享1个K/V head；KV Cache最小（原来的1/32）；精度损失明显，复杂推理任务下质量下降
- **GQA（Grouped-Query Attention）**：将Q heads分成G组，每组共享1个K/V head；LLaMA-3-8B: Q=32, KV=8, G=4；KV Cache是MHA的1/4；精度接近MHA，速度接近MQA
- **KV Cache缩小倍数 = num_q_heads / num_kv_heads = G**
- **从MHA转为GQA**：对同组的多个KV heads取平均（mean-pooling），再用少量数据继续训练（uptrain）恢复精度
- **主流模型选择**：LLaMA-3、Qwen2.5、Mistral等均使用GQA；GQA是目前的事实标准

---

## 小任务（10分钟）

**计算并发能力提升**：假设GPU 24GB显存，模型参数占16GB，剩余8GB给KV Cache，seq=4096，FP16。

以标准MHA（num_q_heads=num_kv_heads=32，head_dim=128，32层）计算：
1. 每个请求的KV Cache大小 = ?
2. 最多支持多少个并发请求？

以GQA（G=4，num_kv_heads=8）计算：
1. 每个请求的KV Cache大小 = ?
2. 最多支持多少个并发请求？
3. 并发能力提升了几倍？

> 参考答案：
> MHA：每请求 = 2×32×32×128×4096×2 = 2,147,483,648 Byte = 2 GB；最多 8/2 = 4 个并发
> GQA (G=4)：每请求 = 2×32×8×128×4096×2 = 536,870,912 Byte = 512 MB；最多 8/0.5 = 16 个并发
> 并发能力提升 = 16/4 = 4倍，与G值完全对应

---

## 自测（5分钟）

**问题1**：GQA中G=1和G=num_q_heads分别对应什么架构？
> G=1：每个Q head对应1个K/V head，即MHA（所有head各自独立）；G=num_q_heads：所有Q heads共享1个K/V head，即MQA（极致压缩但精度损失大）。

**问题2**：从已有MHA模型转换为GQA为什么可行？mean-pooling为什么不会导致严重精度损失？
> 同一组内的多个KV heads在训练中通常学到了相似的表示（因为它们服务于功能相关的Q heads），平均后信息损失较小。再加上少量数据的uptrain可以快速恢复精度，整体精度损失通常可以忽略（PPL差距<0.1）。

---

## 明日预告
明天学习StreamingLLM：attention sink现象和如何用固定大小的KV Cache实现"无限长度"推理。
