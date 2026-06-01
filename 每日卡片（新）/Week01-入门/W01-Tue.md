# Week 1 · 周二（5.26）：GPT-2前向推理流程

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解一个token从输入到输出的完整前向传播路径，能说清楚每一步做了什么

---

## 快速热身（5分钟）
今天是第一天，直接进入正题。

---

## 精读材料（25分钟）
- 阅读 Jay Alammar 的 "The Illustrated GPT-2"：https://jalammar.github.io/illustrated-gpt2/
- **只需读到 "The Output" 部分即可**，不用读完全文
- 重点关注：每一层的输入和输出是什么形状，信息如何流动

---

## 核心知识点（15分钟）
认真理解以下5个概念，建立清晰的图像：

- **Token Embedding + Positional Encoding**：离散token → 连续向量，加入位置信息
- **Multi-Head Attention**：Q/K/V均来自同一输入（self-attention），多头并行捕捉不同模式
- **FFN**：两层线性变换 + 激活函数，做非线性特征变换
- **Layer Norm（Pre-LN）**：GPT-2在attention/FFN之前做归一化，稳定训练
- **最终输出**：hidden_state → 线性层 → logits（维度=vocab_size） → softmax/sampling → 下一个token

---

## 小任务（10分钟）
用文字描述前向传播的完整路径（不用画图，用箭头文字即可）：

```
input_token → ??? → ??? → ... → output_token
```

参考答案：
> input_token → embedding_lookup → +pos_encoding → [Layer×N: LN→MHA→残差→LN→FFN→残差] → final_LN → linear(hidden→vocab) → logits → softmax/sampling → output_token

---

## 自测（5分钟）
**问题1**：什么是自回归（autoregressive）？

> 每次生成一个token，将已生成的所有token作为输入再预测下一个token。即第t步的输出依赖第1到t-1步的所有输出。生成过程是串行的、逐步的。

**问题2**：Attention中的Q、K、V分别从哪来？

> 在self-attention中，Q/K/V都来自同一个输入向量x，分别经过三个不同的线性变换矩阵W_Q、W_K、W_V得到。

---

## 明日预告
明天学习推理的两个阶段（Prefill vs Decode），理解为什么生成速度慢
