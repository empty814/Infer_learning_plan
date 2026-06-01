# Week 14 · 周一（8.25）：Tensor Parallelism（上）- MLP层切分

> 预计时间：60分钟｜类型：论文精读

## 快速回顾（5分钟）
**Q：为什么说LLM推理系统需要分布式部署？单卡有什么根本限制？**

> 显存容量限制：一张A100(80GB)大约只能装下70B FP16模型的权重（140GB），超过这个规模必须多卡。此外即使放得下，单卡的显存带宽也可能成为decode阶段的吞吐瓶颈。

---

## 精读材料（25分钟）
- 论文：*Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism* (Shoeybi et al., 2019)
- 参考：https://arxiv.org/abs/1909.08053
- **只读 Section 3（Model Parallel Transformers的MLP部分）**
- 重点关注：Column Parallel和Row Parallel的切分方式、为什么两层组合只需一次all-reduce

---

## 核心知识点（15分钟）

- **Column Parallel Linear**：权重矩阵按列切分，每卡计算输出的一部分列（部分输出神经元），每卡都接收完整输入
- **Row Parallel Linear**：权重矩阵按行切分，每卡计算部分结果（partial sum），最后all-reduce求和得完整输出
- **MLP层组合**：Column Parallel → GeLU（无通信，逐元素可独立）→ Row Parallel → All-Reduce
- **一个完整MLP前向只需一次all-reduce通信**
- **输入X**：不需要切分，每卡都持有完整的输入（Column Parallel情况下）

---

## 小任务（10分钟）
用文字描述：如果MLP两个Linear都用Column Parallel会怎样？

> 参考答案：第一个Column Parallel输出的是部分列，第二个Linear需要完整的输入行才能计算，所以必须先做一次all-gather通信拼接完整输入，增加了通信次数。而Column+Row的组合巧妙地让中间不需要通信，是精心设计的最优方案。

---

## 自测（5分钟）
**问题1**：为什么Column Parallel之后接GeLU不需要通信？

> 因为GeLU是逐元素操作，每卡持有的是输出的不同列（不同神经元），可以独立计算GeLU，不依赖其他卡的数据。

**问题2**：Row Parallel为什么最后需要all-reduce而不是all-gather？

> 因为Row Parallel中每卡计算的是最终结果的"部分和"（partial sum），需要对应位置相加才能得到完整结果，这正是all-reduce（reduce-sum）的语义。而all-gather是拼接，适用于每卡持有不同片段的情况。

---

## 明日预告
明天学习Attention层的TP切分方式，以及all-reduce通信量的计算公式
