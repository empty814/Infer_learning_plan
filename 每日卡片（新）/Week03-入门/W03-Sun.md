# Week 3 · 周日（6.15）：入门阶段总结

> 预计时间：180分钟｜类型：综合总结 + 自检

## 今日目标
完成3周入门阶段的完整回顾，能力自检，画出推理全链路图，明确进阶方向优先级。

---

## 第一小时：深度回顾与整理（60分钟）

### 回顾入门三周的知识脉络

按以下结构，将三周所学整理成一套连贯的叙述（不看笔记，尽量凭记忆写）：

**Week 1 核心（基础环境）**：
- GPU基础参数、模型加载方式（HuggingFace、GGUF、AWQ）
- 显存计算公式：参数显存 + KV Cache显存
- 第一次跑通本地LLM推理

**Week 2 核心（GPU硬件原理）**：
- CUDA线程层次（Grid/Block/Warp/Thread）
- 显存层次（HBM/L2/Shared Memory/Register）及带宽比
- Tensor Core与精度/算力的关系
- 理论decode速度公式：token/s = 带宽 / 模型大小
- Roofline Model：memory-bound vs compute-bound的判断

**Week 3 核心（推理框架）**：
- 优化技术三层分类（模型/系统/硬件）
- vLLM：PagedAttention + Continuous Batching
- SGLang：RadixAttention + FlashInfer + Constrained Decoding
- TRT-LLM：编译优化 + 静态约束 + 极致性能

### 完成能力自检清单

逐项确认，未掌握的记录下来：

- [ ] 会用vLLM/SGLang加载并运行一个量化模型（AWQ格式）
- [ ] 会计算给定模型的显存需求（参数显存 + KV Cache显存）
- [ ] 能解释memory-bound和compute-bound的区别及推理含义
- [ ] 会用nvidia-smi / Nsight观察GPU利用情况
- [ ] 能说出量化/KV Cache/Batching/Flash Attention的核心思想
- [ ] 能解释PagedAttention与传统KV Cache管理的区别
- [ ] 能根据业务场景（延迟/吞吐/灵活性）推荐合适的推理框架

---

## 第二部分：推理全链路图绘制（30分钟）

画一张从Prompt输入到最终输出的完整数据流图，标注：

```
[Prompt输入]
    ↓ Tokenize
[Token序列]
    ↓ Prefill（并行计算所有输入token的KV）
    ↓ 瓶颈：compute-bound（算力决定速度）
    ↓ 优化：Flash Attention / Tensor Core / 算子融合
[KV Cache存储] ← PagedAttention管理，RadixAttention复用前缀
    ↓ Decode Loop（逐token自回归生成）
    ↓ 瓶颈：memory-bound（带宽决定速度）
    ↓ 优化：量化（减小模型）/ 加batch（提高算术强度）/ 投机解码
    ↓ Sampling（temperature/top-p选token）
    ↓ Detokenize
[文本输出]
```

在图上标注各优化技术作用的具体位置。

---

## 综合思考（30分钟）

以下三道综合题，结合三周所学作答：

**思考题1**：为什么"7B INT4在5070Ti上比FP16快约4倍"？请从显存层次、Tensor Core、Roofline Model三个角度解释。

> 参考思路：
> - 显存层次角度：INT4权重体积是FP16的1/4（3.5GB vs 14GB），decode阶段从HBM加载权重的时间减少4倍，这直接决定token/s
> - Tensor Core角度：INT4的Tensor Core算力是FP16的4倍（4× 吞吐），但在memory-bound区域，算力并非瓶颈，这个收益主要在compute-bound场景体现
> - Roofline角度：decode是memory-bound（算术强度≈1），瓶颈在带宽斜线段，减小模型相当于让同样的带宽"搬运"更少的数据，效果直接线性

**思考题2**：一个生产系统同时要支持"低延迟单次对话"和"高吞吐批量处理"，这两个目标有何矛盾？有什么方案可以兼顾？

> 参考思路：
> - 矛盾：低延迟要求小batch或快速响应单个请求；高吞吐要求大batch摊薄权重加载开销。两者在调度上互相竞争显存和计算资源
> - 兼顾方案：(1) 请求分级队列——在线请求走低延迟通道（小batch优先），批量请求走高吞吐通道；(2) Continuous Batching动态填充——在线请求完成后立即用批量请求填充，避免GPU空闲；(3) 部署多实例——在线和离线推理分开部署不同规格实例

**思考题3**：如果你要向一个没有AI背景的工程师解释"为什么LLM推理这么贵"，你会怎么说？（控制在5句话以内）

> 参考思路：每次生成一个词，都需要把整个模型（几GB到几百GB）从显卡内存读一遍；因为模型太大，一张显卡装不下，可能要用4张、8张甚至更多；显卡本身就很贵，而且大部分时间还在等数据搬运而不是真正"计算"；要提速只能要么买更快的显卡、要么压缩模型（量化）、要么多个请求共享同一次权重加载（批处理）；所以推理的成本本质是"高速内存 + 带宽"的成本，跟普通计算的瓶颈完全不同。

---

## Week 3 总结（30分钟）

填写以下框架：

### 核心概念回顾
- 三层优化技术：____（各层1个代表技术）
- vLLM核心创新：____（用一句话描述PagedAttention）
- SGLang独特优势：____（用一句话描述RadixAttention）
- TRT-LLM适用场景：____

### 重要数字和关系
- Continuous Batching相比Static Batching吞吐提升：约 ____×
- PagedAttention将显存利用率从 ____% 提升到接近 100%
- INT4量化将7B模型decode速度从 ~____ 提升到 ~____ tok/s（5070Ti）

### 认知变化
- 对推理框架的认知从"只是个HTTP服务器"变为：____
- 最让我印象深刻的技术细节是：____，因为____

### 疑问与下周计划
- 还没搞懂的问题：
  1. ____
  2. ____
- 进阶阶段优先想深入的方向（从以下选3个排序）：
  - 量化原理深入（GPTQ/AWQ算法）
  - KV Cache优化（GQA/MQA/压缩/量化KV）
  - Flash Attention原理与实现
  - 投机解码（算法设计与工程实现）
  - 分布式推理（Tensor Parallel/Pipeline Parallel）

---

## 下周预告

恭喜完成入门阶段！下周进入 Week 4（进阶）：
- 深入量化技术原理（GPTQ/AWQ/FP8）
- 理解KV Cache优化（GQA/MQA、KV Cache量化）
- 开始接触Flash Attention的实现原理

带着入门阶段建立的"硬件→瓶颈→框架→优化"完整认知框架，进阶内容会更容易抓住本质。
