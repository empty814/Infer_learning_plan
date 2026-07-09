# DSpark 前沿推理加速学习计划

> 目标：以 DSpark 为主线，先读懂论文和关键代码，再用 DFlash/Eagle3 做对照，最后把 speculative decoding 放回生产 serving 调度问题里理解。原 19 周计划作为知识库，遇到卡点再定点补课。

## 学习原则

- 主线先行：先把 DSpark 自己读成闭环，再扩展到 Eagle3、DFlash 和 serving 系统。
- 两遍读论文：第一遍抓问题、方法图、实验结论；第二遍看公式、训练目标、调度算法和附录正确性。
- 代码验证论文：论文第二遍之后立刻读 DeepSpec 的 DSpark 主路径，用代码固定理解。
- 对照阅读：Eagle3 和 DFlash 是解释 DSpark 设计取舍的对照材料，不是早期主线。
- 系统牵引：始终把方法放回 serving 场景中看，包括吞吐、单用户速度、SLA、batch size、KV cache、CUDA graph。
- 不完整复现训练：DeepSpec 默认训练和 target cache 规模很重，前期以读代码、跑小评估、写 toy scheduler、画数据流为主。

## 总体路线

```text
材料准备
  -> 推理加速最小基础
  -> DSpark paper 第一遍
  -> DSpark paper 第二遍
  -> DeepSpec DSpark 主链路代码
  -> DFlash / Eagle3 对照阅读
  -> toy scheduler + 总结输出
```

## 第 0 天：材料准备

目标：把材料收齐，避免边学边找资料。

必读材料：

- IT之家 DSpark 新闻：https://www.ithome.com/0/969/379.htm
- DeepSpec GitHub：https://github.com/deepseek-ai/DeepSpec
- DeepSpec 仓库中的 `DSpark_paper.pdf`
- DeepSpec README
- 本地代码库：`/home/lhz/Documents/projects/DeepSpec`

产出：

- 一页笔记：DSpark 解决什么问题、对比谁、声称提升什么指标。
- 一个术语表：draft model、target model、accepted length、verification、SLA、confidence scheduling、prefix scheduling、SPS。

## 第 1 周：推理加速最小基础

目标：只补足读 DSpark 必需的推理基础，不陷入完整课程。

Day 1：自回归推理与 prefill/decode

- 理解为什么生成阶段逐 token 串行。
- 搞清楚 prefill 和 decode 的计算/内存差异。
- 回看原计划：Week01 GPT-2 前向、Week01/02 prefill-decode 相关卡片。

Day 2：KV cache 与 decode memory-bound

- 理解 KV cache 为什么让 decode 变成显存带宽问题。
- 画出每生成一个 token 时读哪些 KV、写哪些 KV。

Day 3：batching 与 serving 指标

- 理解 latency、throughput、SLA、batch size 的冲突。
- 区分单用户速度 `tok/s/user` 和系统总吞吐 `token/s/gpu`。
- 回看原计划：Week12 Orca continuous batching。

Day 4：标准 speculative decoding

- 理解小模型 draft、大模型 verify、接受连续前缀。
- 重点：为什么是 lossless，为什么能加速，为什么接受率决定收益。
- 写出直觉公式：每 token 延迟约等于 `(T_draft + T_verify) / accepted_length`。

Day 5：验收题

- 用自己的话解释：如果 draft 生成 5 个 token，target 一次验证，哪些 token 会被接受，哪些会被丢弃。
- 解释为什么高并发 serving 下，“多验证 token”不一定更快。

周产出：

- 一张图：普通 decode vs speculative decode。
- 一页笔记：DSpark 为什么要在高并发 serving 下重新设计 speculative decoding。

## 第 2 周：DSpark 论文第一遍

目标：建立 DSpark 的整体心智模型，不追求细节全懂。

Day 1：读 Abstract + Introduction

- 抓住两个问题：并行 draft 后缀接受率下降；固定验证长度浪费 target 计算。
- 对照新闻中的描述：DSpark 主要解决候选质量和验证资源分配。

Day 2：读 Background + Method 总图

- 画出 DSpark 数据流：

```text
input prefix
  -> parallel backbone
  -> base logits / hidden states for candidate positions
  -> Markov head or RNN head injects sequential dependency
  -> candidate tokens + confidence
  -> prefix scheduler
  -> target model verifies dynamic prefix
```

Day 3：理解半自回归 draft

- 重点区分 DFlash 式并行主干和 Eagle3 式顺序依赖。
- 不要求推公式，只要说清楚：为什么少量顺序模块可以提高后缀 token 的接受率。
- 先记住 Markov head 的核心形式：`final_logits = base_logits + W1[prev_token] @ W2`。

Day 4：理解 confidence-scheduled verification

- 搞清楚每个候选位置的 confidence 表示什么：条件接受概率，不是普通分类置信度。
- 理解为什么验证长度不应该固定，而应该随并发、置信度和硬件吞吐动态变化。

Day 5：理解生产部署约束

- 重点看 CUDA graph、异步调度、动态变长验证、token flattening。
- 目标：知道这些是 serving 工程问题，不是模型结构问题。

周产出：

- 一页 DSpark 总结：问题、方法、实验、限制。
- 一张总图：算法侧、系统侧、工程侧分别解决什么问题。

## 第 3 周：DSpark 论文第二遍精读

目标：把第一遍的模糊理解变成可复述的技术细节。

Day 1：speculative decoding 公式与 lossless 验证

- 理解 accepted length、bonus token、target verification 的关系。
- 搞清楚为什么 draft probability 必须可计算。
- 读附录 A，理解不满足非预知性会怎样破坏 lossless。

Day 2：Markov head 与 RNN head

- 精读半自回归生成部分。
- 比较 Markov head 和 RNN head 的表达能力、计算开销、部署复杂度。
- 记录生产部署为什么默认选择 Markov head。

Day 3：confidence head 与 calibration

- 理解 confidence head 预测的是每个位置的条件接受概率。
- 理解 prefix survival probability 是条件概率的 cumulative product。
- 理解为什么 STS calibration 对调度有用。

Day 4：hardware-aware prefix scheduler

- 理解调度目标：不是单请求最长接受，而是全局吞吐最大化。
- 把“给定并发请求和每个位置置信度，选择验证前缀长度”描述成资源分配问题。
- 理解 `Theta = expected accepted tokens * SPS(batch_size)`。

Day 5：实验与部署结果复盘

- 区分离线 accepted length、在线 per-user tok/s、aggregate throughput。
- 特别关注 DSpark 相比 MTP-1、Eagle3、DFlash 的不同指标。
- 记录论文局限：低接受率请求仍会付出固定 draft-side 成本。

周产出：

- 一份 2-3 页精读笔记。
- 一张方法分解表：模型结构、训练目标、置信度、调度、系统集成、实验。

## 第 4 周：DeepSpec 代码第一遍，只看 DSpark 主路径

目标：用代码验证论文，不追求读完整仓库，不做全量训练。

Day 1：仓库结构与配置入口

- 看 `README.md`、`train.py`、`eval.py`、`config/dspark/`。
- 重点看 `config/dspark/dspark_qwen3_4b.py`。
- 记录默认配置：`block_size=7`、`num_draft_layers=5`、`markov_rank=256`、`markov_head_type='vanilla'`、`confidence_head_with_markov=True`。

Day 2：Markov head 实现

- 读 `deepspec/modeling/dspark/markov_head.py`。
- 理解 `VanillaMarkov`：`Embedding(vocab_size, rank)` + `Linear(rank, vocab_size, bias=False)`。
- 写出训练/推理两种路径下的 Markov head 伪代码。

Day 3：模型 forward 与训练数据流

- 读 `deepspec/modeling/dspark/qwen3/modeling.py`。
- 找到 `prev_token_ids` 如何构造：`[anchor_token, target_ids[:, :, :-1]]`。
- 找到 `apply_block_logits` 如何把 Markov bias 加到 `draft_logits` 上。

Day 4：评估 draft 逻辑

- 读 `deepspec/eval/dspark/draft_ops.py`。
- 找到 `sample_block_tokens` 如何用采样出的 token 串行滚动。
- 理解开源 eval 里的 confidence threshold 是单请求截断，不等同于论文生产系统里的 hardware-aware batch scheduler。

Day 5：loss 与 DFlash 退化关系

- 读 `deepspec/modeling/dspark/loss.py`。
- 理解 CE loss、L1/TV distribution matching、confidence loss。
- 对比 `config/dflash/`：`markov_rank=0`、`confidence_head_alpha=0.0`。

周产出：

- DeepSpec DSpark 主链路代码地图。
- 一张“论文概念 -> 代码文件/函数”的映射表。
- 一个最小代码理解结论：DFlash 如何在同一框架中退化出来。

## 第 5 周：DFlash / Eagle3 对照阅读

目标：不是系统掌握两篇论文，而是解释 DSpark 为什么这样设计。

Day 1：DFlash 对照

- 读 DFlash 的 Abstract + Introduction + 方法图。
- 抓住并行 draft 的价值：draft 延迟几乎不随候选长度线性增长。
- 抓住短板：block 内 token 缺少前缀依赖，后缀接受率下降。

Day 2：Eagle3 对照

- 读 Eagle/Eagle3 的问题设定和核心方法。
- 抓住自回归 draft 的优势：后缀位置能利用已 draft token。
- 抓住代价：draft latency 随候选长度增加。

Day 3：回到 DSpark 的设计取舍

- 解释为什么 DSpark 不是简单堆更深 DFlash。
- 解释为什么 DSpark 也不是直接采用 Eagle3 式完整自回归 draft。
- 用“parallel backbone + lightweight sequential head”复述 DSpark 的折中。

Day 4：对比实验复盘

- 回看 DSpark Table 1 和 Figure 2/3/4。
- 关注 position-wise conditional acceptance。
- 解释为什么第一 token 容量优势和后缀 decay 会同时存在。

Day 5：验收题

- 回答：为什么五层 DFlash 可能不如两层 DSpark？
- 回答：为什么 Eagle3 接受率稳定，但 DSpark 仍要保留并行主干？

周产出：

- 一张对照表：Eagle3、DFlash、DSpark 的强项、弱项、适用场景。
- 一张图：DFlash 并行 draft vs Eagle3 自回归 draft vs DSpark 半自回归 draft。

## 第 6 周：系统调度 toy 实验与总结输出

目标：把 DSpark 从“模型方法”提升为“生产 serving 调度问题”来理解。

Day 1：toy scheduler 设计

- 手写几个请求的 confidence 序列，例如 `[0.9, 0.8, 0.5]`。
- 手写一个离散 SPS 表，例如 `SPS(2)=100, SPS(3)=95, SPS(4)=80`。
- 明确 batch size、expected accepted tokens、throughput 的计算方式。

Day 2：实现简化 prefix scheduler

- 计算每个请求的 prefix survival probabilities。
- 按 survival probability 排序候选 prefix extension。
- 沿 greedy path 计算 `Theta = tau * SPS(B)`。

Day 3：分析负载变化

- 改变 SPS 表模拟低负载和高负载。
- 观察 scheduler 如何从“多验证”变成“少验证”。
- 写出为什么固定 confidence threshold 不够。

Day 4：整理知乎/技术笔记

- 文章结构建议：

```text
1. speculative decoding 的瓶颈
2. parallel drafter 的 suffix decay
3. DSpark 的 Markov head
4. confidence-scheduled verification
5. 为什么这是生产服务调度问题
6. DeepSpec 代码中的实现对应
```

Day 5：总验收

- 不看论文，讲清楚 DSpark 的三层价值：
  - 算法侧：半自回归 head 修正纯并行 drafter 的后缀 decay。
  - 系统侧：confidence-scheduled verification 才是线上吞吐收益的关键。
  - 工程侧：异步调度、capacity profiling、variable-length verification kernel 支持落地。

周产出：

- 一个 toy scheduler 脚本或伪代码。
- 一篇可以发布的技术文章草稿。
- 一张最终总图：DSpark 从 draft model 到 serving scheduler 的全链路。

## 反向补课索引

遇到这些问题时，再回到原计划补对应卡片。

不懂 Transformer 前向：

- 补 Week01 GPT-2 前向推理流程。

不懂 prefill/decode：

- 补 Week01-Week02 中推理阶段、KV cache、decode 串行瓶颈。

不懂 attention IO：

- 补 Week08 FlashAttention 与标准 attention IO 瓶颈。

不懂 batching 和 serving：

- 补 Week12 Orca continuous batching。
- 补 Week19 SGLang RadixCache / overlap scheduling。

不懂显存管理：

- 补 PagedAttention、KV cache block、prefix cache。

不懂量化和模型压缩：

- 暂时只补基础概念，不作为 DSpark 主线。
- 补 Week04 量化基础即可。

不懂 diffusion draft：

- 只补 block diffusion 与 draft generation 相关内容。
- 不需要系统学习图像扩散模型。

不懂 CUDA graph / kernel：

- 先只理解“为什么动态 shape 会影响 serving pipeline”。
- 等读到论文第 5 节和 toy scheduler 后，再补 CUDA graph、ZOS、变长 verification kernel。

## 每周固定模板

每周只做三类产出：

- 一张图：系统图、数据流图或对比图。
- 一页笔记：问题、方法、结果、限制。
- 一个验收问题：能否不用论文原文讲清楚核心机制。

## 关键判断

DSpark 适合作为主线，因为它把当前推理加速的几个核心问题压在一起：

- 模型侧：draft model 怎么设计。
- 算法侧：speculative decoding 如何保证无损。
- 系统侧：target verification 如何在高并发下调度。
- 工程侧：CUDA graph、动态 batch、变长 prefix 如何落地。

原 19 周计划适合作为知识库，不适合继续线性推进。新的节奏应该是：先读 DSpark，卡住就补，补完马上回主线。
