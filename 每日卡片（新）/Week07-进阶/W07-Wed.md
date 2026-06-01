# Week 7 · 周三（7.9）：FP8 KV Cache——格式与显存收益

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解FP8的两种子格式及其区别，能计算FP8 KV Cache带来的显存收益，掌握其适用场景

---

## 快速回顾（5分钟）

**问题**：Prefix caching中，第一个请求与第二个请求在TTFT上有什么区别？为什么？

> 第一个请求无任何加速，因为cache为空，必须完整执行prefill计算所有token的KV Cache，同时将结果存入cache。第二个请求开始，如果前缀相同则可跳过对应blocks的prefill，TTFT显著降低（理论上可节省95%以上的prefill时间）。

---

## 精读材料（20分钟）

- vLLM文档：`--kv-cache-dtype` 参数说明
- IEEE 754 FP8标准简介（搜索"FP8 E4M3 E5M2"即可找到简明介绍）
- **只需读**：FP8格式定义部分（E4M3和E5M2的比较），以及vLLM中kv-cache-dtype的参数说明
- 重点关注：为什么KV Cache选E4M3而非E5M2？在线量化（runtime cast）意味着什么？

---

## 核心知识点（15分钟）

- **FP16格式**：1 sign + 5 exponent + 10 mantissa = 2 bytes，表示范围和精度均衡
- **FP8 E4M3**：1 sign + 4 exponent + 3 mantissa = 1 byte，精度更高（8个尾数级别），范围[-448, 448]
- **FP8 E5M2**：1 sign + 5 exponent + 2 mantissa = 1 byte，范围更大但精度更低（4个尾数级别）
- **KV Cache选E4M3的原因**：KV数值经LayerNorm后范围有限，不需要E5M2的大范围；但attention计算对精度敏感，E4M3的更高精度更重要
- **在线量化（runtime cast）**：无需离线校准，运行时直接将FP16 KV值cast为FP8存储，读取时cast回FP16计算；任何模型都能直接使用，代价是有轻微cast开销

---

## 小任务（10分钟）

**计算显存对比**：LLaMA-3-8B在seq=8192、batch=1、FP16 KV Cache时，每token KV = 128KB，总KV Cache = 128KB × 8192 ≈ 1GB。如果改用FP8，总KV Cache是多少？相同显存下能支持多长的序列？

> 参考答案：FP8每token KV = 64KB（减半），总KV Cache = 64KB × 8192 = 512MB。相同1GB显存下，FP8可支持1GB/64KB = 16384个token，即2倍序列长度。

---

## 自测（5分钟）

**问题1**：FP8 E4M3和E5M2有什么区别？为什么KV Cache通常选E4M3？

> E4M3有4位指数3位尾数，范围[-448,448]但精度更高（8个尾数级别）。E5M2有5位指数2位尾数，范围更大[-57344,57344]但精度更低（4个尾数级别）。KV Cache的数值通常经过LayerNorm，范围不大，但attention计算对精度敏感，所以选精度更高的E4M3。

**问题2**：如果GPU不支持FP8（如A100），有什么替代方案来减少KV Cache显存？

> 替代方案：(1) 使用INT8量化（A100支持INT8 Tensor Core）；(2) 使用PagedAttention提高显存利用率；(3) 使用token eviction策略减少保留的token数；(4) 选择GQA/MQA架构的模型；(5) 使用prefix caching减少重复计算和存储。

---

## 明日预告
明天从三个维度（分配/压缩/架构）系统梳理KV Cache所有优化方法，建立完整知识框架。
