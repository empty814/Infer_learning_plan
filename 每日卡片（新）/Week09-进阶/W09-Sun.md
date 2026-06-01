# Week 9 · 周日（7.27）：注意力优化回顾 + 闭卷手推 + 综合总结

> 预计时间：180分钟

---

## 闭卷手推练习（60分钟）

不看任何笔记，完成以下推导（纸笔）：

### 练习1：Online Softmax完整公式（20分钟）

从标准softmax定义出发，推导两块合并时的：
1. m_new 的表达式
2. l_new 的完整推导过程（从换底技巧开始）
3. O_new 的rescale公式（O_1是block 1的局部输出）

完成后对照W08-Wed的核心知识点核查。

### 练习2：FA v1 IO复杂度推导（20分钟）

给定：SRAM大小M，head dimension d，seq_len N，从以下步骤推导：
1. Bc = ？（从SRAM约束推导）
2. 外循环读KV总量
3. 内循环读Q写O总量
4. 代入Bc化简，得到O(N²d²/M)

完成后对照W08-Thu核查。

### 练习3：Flash Decoding并行度计算（20分钟）

给定：batch=2, num_heads=32, seq_len=16384, k_splits=16。
1. 标准FA的并行度是多少？
2. Flash Decoding的并行度是多少？
3. Reduce阶段的伪代码（3行）

---

## 综合思考（30分钟）

**问题1**：假设你是DeepSeek团队，为什么要在预训练时就采用MLA而不是等模型训练完再做KV Cache量化（如KIVI INT4）？两种方案在效果和代价上有什么根本区别？

> 参考思路：MLA的压缩是"无损"的——W_down和W_up是learned的，模型在训练时就学会了用576维的latent表达和恢复高质量的KV，几乎不损失模型性能（论文显示质量与MHA相当甚至略好）。KIVI INT4是量化，有精度损失（INT4表示范围有限），且量化误差不可避免地影响长序列的attention质量。在640B参数的模型上，57倍的KV Cache压缩意味着可以支持的batch size从1增到69，对商业化推理服务的经济效益巨大。代价是需要从头训练（但DeepSeek在训练新模型，这是可接受的）。

**问题2**：假设你要同时优化一个模型的prefill延迟和decode延迟（如用于RAG系统，每次先处理长文档再生成答案），应该选择什么组合方案？

> 参考思路：Prefill优化：FA v2/v3（减少长文档prefill的IO，O(N²d²/M)而非O(N²)）；Decode优化：Flash Decoding（沿KV维度split-K，提升decode并行度）；架构层面：GQA/MLA（减少KV Cache基础大小，使Prefill生成的KV Cache更小）；系统层面：FlashInfer（统一管理prefill和decode的KV Cache，PagedKV减少碎片）；Prefix Caching（如果多次查询相同文档）。关键：prefill和decode的瓶颈不同，需要分别针对性优化。

**问题3**：FA v3只能在H100上发挥全部优势，在A100上也能使用吗？效果如何？

> 参考思路：FA v3的部分优化（如software pipelining的思想）可以在A100上实现，但无法利用TMA（Tensor Memory Accelerator）和WGMMA（异步矩阵乘）这两个H100专有的硬件特性。FP8 Tensor Core也是H100/L40S专有的。在A100上运行FA v3，实际上退化为类似FA v2的行为（同步执行，无法overlap IO和计算），获得的提升有限。因此A100上应该使用FA v2，H100上才值得升级到FA v3。

---

## Week 9 总结（30分钟）

请完成以下填空框架：

**本周核心概念**：
- FA v3针对H100的两个专有硬件特性：____和____
- Flash Decoding的split-K并行度提升公式：从batch×heads提升到____
- MLA的存储内容：每token per layer缓存____（而不是K和V），大小约____
- FlashInfer与FlashAttention的核心区别：前者面向____，后者面向____
- 注意力优化选型的核心判断：Prefill用____，Decode用____，大KV Cache用____

**重要数字**：
- FA v1的IO加速比（N=8192, d=128, A100）：约____x
- FA v2的硬件利用率：____
- Flash Decoding在batch=1, heads=32时的并行度（k_splits=16）：____
- MLA的KV Cache压缩比（vs MHA，DeepSeek-V2参数）：约____x
- FlashInfer在decode时支持的最长seq_len（典型配置）：____

**本周最重要的认知**：
（用1-2句话）

**本周疑问**：
（记录待解答的问题）

---

> 参考答案：
> FA v3：TMA（Tensor Memory Accelerator）和WGMMA（Warpgroup Matrix Multiply-Accumulate）
> batch×heads×k_splits
> latent向量c_t（d_latent+d_rope=576维），1.125KB
> serving，训练
> FA系列，Flash Decoding，MLA/GQA
> 数字：~7x；50-73%；512；~57x；取决于显存，通常支持到128K+
