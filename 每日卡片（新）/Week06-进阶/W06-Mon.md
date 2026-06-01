# Week 6 · 周一（6.30）：KV Cache大小计算

> 预计时间：60分钟｜类型：公式推导 + 计算练习

## 今日目标
能用公式精确计算任意模型在不同序列长度和batch size下的KV Cache显存占用，理解KV Cache是长序列推理的主要瓶颈。

---

## 快速回顾（5分钟）

**问题**：AWQ INT4量化可以将7B模型显存从14GB压缩到约多少？decode token/s理论上提升几倍？
> AWQ INT4将7B模型压缩到约4.5GB（含scale overhead），理论decode token/s从~40提升到~90 tok/s，接近4倍（因为显存带宽是瓶颈，权重缩小4倍则搬运时间缩短约4倍）。

---

## 精读材料（20分钟）

- vLLM文档中 Memory Profiling 部分：https://docs.vllm.ai
- LLaMA-3技术报告中的模型参数表（只查模型架构数字）
- **重点理解**：KV Cache公式中每个参数的含义，以及GQA（Grouped-Query Attention）如何减少KV Cache大小

---

## 核心知识点（15分钟）

- **KV Cache公式**：KV_Cache = 2 × num_layers × num_kv_heads × head_dim × seq_len × batch_size × dtype_bytes
- **公式中"2"的来源**：Key 和 Value 各存一份
- **GQA减少KV Cache**：LLaMA-3-8B使用 Q=32 heads，KV=8 heads（G=4），KV Cache相比MHA缩小4倍
- **单token增量**：每生成一个token，每个请求新增的KV Cache = 2 × num_layers × num_kv_heads × head_dim × dtype_bytes（与总seq_len无关，与之前的长度无关）
- **KV Cache是动态增长的**：模型参数显存固定，KV Cache随序列长度线性增长，长序列时可能超过模型本身

---

## 小任务（10分钟）

**用LLaMA-3-8B参数计算以下场景**（32层，8 KV heads，head_dim=128，FP16=2bytes）：

1. 每token新增的KV Cache大小（字节）= ?
2. seq=8192, batch=1 的总KV Cache = ?（GB）
3. seq=4096, batch=8 的总KV Cache = ?（GB）

> 参考答案：
> 1. 单token增量 = 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB
> 2. 8192 × 128 KB = 1,048,576 KB = 1 GB
> 3. 4096 × 128 KB × 8 = 4 GB（比模型本身的4.5GB AWQ权重相当！）

---

## 自测（5分钟）

**问题1**：KV Cache公式中为什么有系数"2"？与模型参数量的计算有何不同？
> 因为需要分别缓存 Key 矩阵和 Value 矩阵，两者形状相同，合计为2倍。模型参数量计算不包含这个系数——权重只存一份（不区分K和V，权重矩阵本身就是参数）。

**问题2**：LLaMA-3-8B使用GQA（Q=32，KV=8），与使用标准MHA（KV=32）相比，KV Cache节省了多少？
> 节省了 1 - 8/32 = 75%，即KV Cache缩小为MHA的1/4。对于batch=8、seq=4096的场景，MHA需要16GB，而GQA（G=4）只需4GB。

---

## 明日预告
明天学习PagedAttention：它如何借鉴OS虚拟内存分页思想，将KV Cache的显存利用率从~50%提升到>95%。
