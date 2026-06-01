# Week 3 · 周五（6.13）：TensorRT-LLM架构与框架对比

> 预计时间：60分钟｜类型：框架学习

## 今日目标
理解TRT-LLM"编译优化"与动态serving框架的本质区别，能根据场景需求选择合适的推理框架。

---

## 快速回顾（5分钟）

**问题**：SGLang的RadixAttention用什么数据结构？在什么场景下比vLLM有明显优势？
> 用基数树（Radix Tree）管理KV Cache前缀，支持最长前缀匹配。在多轮对话、共享system prompt（如RAG）、需要结构化输出等场景下优势明显，因为prefix复用率高，prefill计算量显著减少。

---

## 精读材料（20分钟）

- TensorRT-LLM GitHub README：https://github.com/NVIDIA/TensorRT-LLM
- 官方文档 Quick Start 和 Architecture Overview 部分
- **只读工作流程介绍（convert → build → serve三个阶段）**，不需要看具体API
- 重点关注：编译阶段做了哪些优化，以及编译带来的限制是什么

---

## 核心知识点（15分钟）

- **两阶段流程**：转换权重（convert_checkpoint.py）→ 编译engine（trtllm-build，静态优化）→ runtime执行；换模型或改配置需重新编译
- **编译时静态优化**：算子融合（layer fusion）、kernel auto-tuning（针对具体GPU选最优kernel）、内存布局优化、FP8/INT8量化参数确定
- **编译时的限制**：需预设 max_batch_size、max_input_len、max_seq_len 等上限，运行时不可超过；编译大模型可能需要数小时
- **In-flight Batching**：类似continuous batching，请求级别动态调度，已完成请求立即释放资源
- **适用场景**：固定部署、追求极致性能、NVIDIA H100/A100等新型硬件原生FP8支持；不适合快速迭代和新模型试验

---

## 小任务（10分钟）

**框架选型分析**：根据以下三个场景，各应该选哪个框架（vLLM / SGLang / TRT-LLM）？简要说明理由。

1. 研究团队快速试验新模型，每天换不同架构和权重
2. 生产环境RAG应用，共享长system prompt，追求低TTFT
3. 高频固定场景推理服务，已知所有请求参数范围，追求极致吞吐

> 参考答案：
> 1. vLLM：模型兼容性最广，无需编译，文档全社区大，适合快速迭代
> 2. SGLang：RadixAttention对共享prefix复用率高，Constrained Decoding内置支持，低TTFT
> 3. TRT-LLM：编译时静态优化获得极致单请求性能，已知参数范围可最大化利用编译优化

---

## 自测（5分钟）

**问题1**：TensorRT-LLM为什么需要"编译"阶段？编译了什么？
> 编译将PyTorch模型转换为TensorRT引擎，此过程进行：算子融合（多个小算子合并为一个kernel）、kernel auto-tuning（针对具体GPU选最优CUDA kernel）、内存布局优化、量化参数确定。这些优化需要知道确切硬件和模型结构，必须离线完成，运行时才能获得极致性能。

**问题2**：vLLM为什么不需要编译就能运行？代价是什么？
> vLLM基于PyTorch动态图，直接加载HuggingFace权重即可推理，通过PagedAttention和Continuous Batching在系统层面优化。代价是单个kernel执行效率可能不如TRT-LLM的融合kernel，但换来了极高的灵活性（随时换模型、动态调整参数、新架构支持快）。

---

## 明日预告
明天（周六）集中完成本周所有重型实操：阅读Survey画脑图、安装部署vLLM和SGLang、运行框架对比benchmark测试。
