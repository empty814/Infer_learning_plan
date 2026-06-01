# Week 10 · 周四（7.31）：Medusa——多预测头无需独立Draft模型

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解Medusa如何通过在Target模型上添加多个轻量预测头来实现投机解码，以及它与经典方案的核心差异

---

## 快速回顾（5分钟）

**问题**：验证算法中，拒绝某个位置后为什么必须停止，不能跳过继续验证后面的token？

> 因为后续位置的draft是基于前面token条件生成的。如果位置i被拒绝并重采样了新token，draft在位置i+1, i+2...的预测都是条件在错误位置i token上的，已经完全失效。继续验证这些位置没有意义，必须从新token开始重新draft。

---

## 精读材料（20分钟）

- Cai et al. 2024 "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads"：https://arxiv.org/abs/2401.10774
- **只需读**：Abstract + Section 3（Medusa heads + Tree Attention overview）
- 重点关注：Medusa Head的输入是什么？K个head分别预测哪个位置？为什么不能有自回归依赖？

---

## 核心知识点（15分钟）

- **Medusa Head结构**：在Target模型最后一层hidden state h_t上添加K个轻量FFN头
  - Head 0（原始LM Head）：预测pos t+1
  - Head k（新增FFN）：预测pos t+k+1（k=1,2,...,K）
  - 每个新Head：Linear(d_model, d_model) → SiLU → Linear(d_model, vocab_size)
  - 额外参数量：K × d_model × vocab_size（如K=4, d=4096, vocab=32000 → 约2GB FP16）
- **训练策略**：Medusa-1固定backbone只训head（成本低，几小时）；Medusa-2同时微调backbone（更好精度但成本大）
- **候选生成**：K个head各输出top-p个候选，组成树结构（不是单链），大幅增加命中可能
- **与经典投机解码的核心区别**：不需要独立draft模型，不需要额外显存存小模型，但需要额外训练head；没有自回归依赖，远处位置精度下降
- **无损性**：Medusa-1是近似无损（放松验证标准换取高接受率）；Medusa-2可以严格无损

---

## 小任务（10分钟）

**对比填表**：

| 维度 | 经典投机解码 | Medusa |
|------|-------------|--------|
| Draft来源 | 独立小模型 | Target自身的额外head |
| 额外显存 | 完整小模型大小(如1-2GB) | ? |
| 是否需要训练 | 否（用现成小模型） | ? |
| Draft质量 | 有自回归依赖，较准 | ? |
| 候选结构 | 单条链 | ? |
| 无损保证 | 严格无损（拒绝采样） | ? |

> 参考答案：额外显存≈K×d×vocab×2B（约0.5-2GB）；需要训练head（Medusa-1）或全量微调（Medusa-2）；无自回归依赖，远处位置精度衰减；树状候选（多条路径）；Medusa-1近似无损，Medusa-2严格无损。

---

## 自测（5分钟）

**问题1**：为什么Medusa的预测头不能像自回归模型那样逐步生成？

> 因为Medusa head的目标是利用已有的一次前向结果（hidden state h_t），不增加额外的串行前向步骤。如果逐步生成就变成了一个小的自回归模型，需要多步前向，失去了"零额外延迟生成多个候选"的优势。代价是远处位置精度较低（没有中间token的信息）。

**问题2**：Medusa-1为什么不能保证严格的输出无损？

> 因为Medusa-1使用放松的验证标准（typical acceptance scheme）而非严格的拒绝采样。Head的预测没有自回归依赖，其分布q和条件分布差异较大，严格拒绝采样的接受率会很低。Medusa-1放松验证标准换取高接受率，代价是输出分布只是近似等于Target分布，不适合需要精确分布的场景。

---

## 明日预告
明天学习Tree Attention——Medusa如何通过特殊的attention mask在一次前向中验证整棵候选树的所有路径。
