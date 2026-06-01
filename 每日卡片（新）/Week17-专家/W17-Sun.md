# Week 17 · 周日（9.21）：闭卷回顾算子开发 + Week 17 总结

> 预计时间：180分钟｜类型：综合回顾 + 总结
> 建议节奏：第一小时闭卷自测 → 第二小时综合思考 → 第三小时Week总结

## 今日目标
闭卷检验算子开发模块的掌握程度，完成综合思考，写出两周算子开发的阶段性总结

---

## 第一小时：闭卷自测（60分钟）

**先不看任何笔记，独立回答（30分钟），然后对照笔记评分（30分钟）**

**Q1**：program_id对应GPU硬件的什么概念？Triton和CUDA的编程粒度区别？

**Q2**：为什么GEMM需要K维循环而不是一次加载完？SRAM容量限制是什么意思？

**Q3**：Online Softmax需要维护哪两个变量？处理新KV block时的rescale操作是什么？

**Q4**：autotune的key参数的作用是什么？num_warps和num_stages分别控制什么？

**Q5**：如何从NCU报告判断kernel是memory-bound还是compute-bound？

**Q6**：memory-bound kernel的优化方向有哪些（至少3条）？compute-bound的有哪些？

**Q7**：Triton的BLOCK对应CUTLASS的哪一层抽象？CUTLASS为什么性能更高？

**Q8**：Fused kernel比分开写的kernel快的根本原因（用数字说明：减少了几次HBM读写）？

不看答案，手写一个完整的RMSNorm kernel伪代码（包含所有关键步骤）。

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：如果你要给一个LLM推理框架添加一个自定义的"Fused Add + RMSNorm + Activation"算子，你会如何做？

参考思路：
> (1)先理解计算pattern：对每一行(token)，做 x + residual，然后做RMSNorm，然后做activation（如SiLU）；(2)识别可以融合的原因：三个操作都是逐行的，可以放在同一个program中完成，只需1次HBM读+1次HBM写；(3)Triton实现：每个program处理一行，tl.load整行数据，在SRAM中顺序完成三个操作，tl.store结果；(4)验证正确性，然后autotune；(5)与三个独立算子对比，benchmark验证2-3x加速。

**思考题2**（20分钟）：从这两周学习中，你认为哪个kernel最难实现？哪个概念最难理解？为什么？

（自由思考，写下自己的真实想法）

**思考题3**（20分钟）：如果你需要写一个生产可用的Flash Attention kernel（支持batch、多head、causal mask、变长序列），相比你的简化版需要增加哪些工程工作？

> 参考要点：(1)支持multiple heads——增加head维度的循环或并行化；(2)支持causal mask——在QK计算后对future positions掩码；(3)支持variable-length batch——用cu_seqlens/ragged tensor处理；(4)支持paged KV cache——通过page table间接寻址；(5)完善edge case处理——seq_len=0、head_dim不对齐等；(6)充分的autotune——不同head_dim、seq_len组合的最优config；(7)梯度支持（如果需要训练）。

---

## 第三小时：两周算子开发总结（60分钟）

**完成下面的填空：**

```
算子开发模块核心知识地图：

1. Triton核心编程模型：
   program_id → ___
   tl.arange → ___
   tl.load(mask=mask) → ___（mask的作用：___）
   tl.dot → ___

2. 三类kernel的并行模式：
   Elementwise（VecAdd）：___
   Row-reduction（Softmax/RMSNorm）：___
   Tile GEMM：___

3. Flash Attention的关键：
   问题：standard attention需要O(___) memory
   解决：分块处理，Online Softmax维护___和___
   内存从O(N^2)降为O(___)

4. 性能分析工具：
   NCU核心指标：___SOL% 和 ___SOL%
   判断瓶颈的方法：___
   Roofline图的含义：___

5. 优化方法论：
   Memory-bound优化：___, ___, ___
   Compute-bound优化：___, ___
   通用：先___后优化（不要猜测）

6. 开发workflow（填空）：
   分析pattern → 选___ → 写naive → 验正确性 →
   benchmark → profile → 找瓶颈 → ___ → autotune → 迭代

本阶段（算子开发）最大收获：_______________

算子开发和分布式推理的关系：_______________
```

---

## 下周预告
Week 18 进入框架源码精读：vLLM整体架构走读，从HTTP请求到GPU执行的完整调用链，Scheduler/BlockManager/ModelRunner/Attention Backend各层的职责
