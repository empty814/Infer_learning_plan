# Week 3 · 周三（6.11）：vLLM架构与PagedAttention

> 预计时间：60分钟｜类型：框架学习

## 今日目标
能说出vLLM的核心组件和职责，理解PagedAttention解决的问题和Continuous Batching的工作原理。

---

## 快速回顾（5分钟）

**问题**：量化和蒸馏各自的主要权衡是什么？哪个工程上更常用？
> 量化：无需重训，工具链成熟，几小时完成，有少量精度损失；工程上更常用。蒸馏：需要完整训练流程，周期长成本高，但能获得更小更快的模型，适合产品化固定场景。

---

## 精读材料（25分钟）

- vLLM官方文档架构概览：https://docs.vllm.ai
- vLLM论文摘要：Efficient Memory Management for Large Language Model Serving with PagedAttention
- **只读架构概览部分和论文摘要**，重点理解PagedAttention的设计动机
- 重点关注：传统KV Cache管理的问题是什么，PagedAttention如何解决

---

## 核心知识点（15分钟）

- **传统KV Cache的问题**：为每个请求预分配最大长度的连续显存，导致内部碎片（平均浪费60-80%）和外部碎片，同时能服务的请求数极少
- **PagedAttention**：借鉴OS虚拟内存分页思想，将KV Cache切分为固定大小的block（默认16个token/block），按需分配，显存利用率接近100%
- **Continuous Batching**：每个iteration级别调度请求，有请求完成立即替换新请求，而非等一个batch全部结束；吞吐量可比Static Batching提升2-5倍
- **核心组件**：Scheduler（请求调度）、ModelRunner（执行prefill/decode）、KV Cache Manager（PagedAttention）
- **关键启动参数**：`--quantization awq/gptq/fp8`、`--tensor-parallel-size`、`--gpu-memory-utilization`、`--max-model-len`

---

## 小任务（10分钟）

**理解碎片问题**：假设一个请求最长可能生成2048个token，传统方法预分配2048 token的KV Cache空间。但实际上该请求只生成了100个token。浪费了多少空间（百分比）？如果同时有32个这样的请求，总浪费多少？

> 参考答案：单个请求浪费 = (2048 - 100) / 2048 ≈ 95%。PagedAttention按16个token一block分配，该请求只需 ⌈100/16⌉ = 7 个block = 112个token的空间，浪费仅12个token槽位（约11%）。32个请求下，传统方法白白占用约32 × 2048 × 0.95 ≈ 62,300 token的KV Cache空间。

---

## 自测（5分钟）

**问题1**：PagedAttention解决什么问题？它借鉴了什么系统设计思想？
> 解决KV Cache的显存碎片问题。借鉴操作系统虚拟内存分页的思想，将KV Cache切分为固定大小的物理block，按需分配，显存利用率从20-40%提升到接近100%，从而能同时服务更多请求。

**问题2**：Continuous Batching比Static Batching好在哪里？
> Static Batching要等一个batch中最长请求结束后才处理新请求，短请求完成后GPU空等。Continuous Batching在每个iteration级别调度，一旦有请求完成立即替换为新请求，GPU始终满负荷运行，吞吐量可提升2-5倍。

---

## 明日预告
明天学习SGLang框架：RadixAttention如何实现自动prefix caching，以及与vLLM的核心差异。
