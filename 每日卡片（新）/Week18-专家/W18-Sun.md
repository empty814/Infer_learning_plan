# Week 18 · 周日（9.28）：闭卷回顾vLLM架构 + Week 18 总结

> 预计时间：180分钟｜类型：综合回顾 + 总结
> 建议节奏：第一小时闭卷自测 → 第二小时综合思考 → 第三小时Week总结

## 今日目标
闭卷检验vLLM核心模块的掌握程度，完成综合思考题，写出框架源码精读阶段的阶段性总结

---

## 第一小时：闭卷自测（60分钟）

**先不看任何笔记，独立回答（30分钟），然后对照笔记评分（30分钟）**

**Q1**：vLLM从一个HTTP请求到返回响应，经过哪些核心组件？每个组件的职责是什么？

**Q2**：Scheduler三队列的优先级顺序？当running队列的某个seq资源不足时，触发什么机制？

**Q3**：BlockManager的allocate()、append_slots()、free()各在什么时机调用？

**Q4**：slot_mapping是什么？由谁生成、传给谁、被谁消费？

**Q5**：attn_metadata的核心字段有哪些？prefill和decode各自用到哪些字段？

**Q6**：Attention Backend的forward()函数内部，prefill和decode走的是哪两条不同路径？

**Q7**：Speculative Decoding的draft→verify循环是什么？为什么能保证输出分布等价于纯target模型？

**Q8**：SGLang的RadixCache相比vLLM的APC有什么优势？Overlap Scheduling解决了什么问题？

不看答案，画出vLLM从请求接入到GPU执行的完整数据流图（标注各层关键变量）。

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：如果你要给vLLM添加一个新的attention backend（比如FlashInfer），需要实现哪些接口？关注哪些细节？

> 参考思路：
> (1)继承abstract.py中的AttentionBackend基类，实现`forward(query, key, value, kv_cache, attn_metadata)`接口；(2)prefill路径：调用FlashInfer的varlen prefill API，需要正确处理cu_seqlens参数；(3)decode路径：调用FlashInfer的paged decode API，需要传入block_tables和cache_seqlens；(4)KV cache写入：实现或复用reshape_and_cache逻辑；(5)构建FlashInfer特有的metadata对象（IndptrArray等）；(6)处理edge case：空batch、混合prefill+decode；(7)添加到backend registry，通过配置项切换。

**思考题2**（20分钟）：假设你观察到vLLM的GPU利用率在decode密集时段只有40%，可能的原因有哪些？如何诊断和优化？

> 参考思路：
> (1)decode本身是memory-bound，GPU计算单元确实利用率低——这是正常现象，不一定是问题；(2)如果期望更高利用率，可引入Chunked Prefill：在decode batch中穿插prefill chunk填满计算；(3)诊断：用NCU/nsys profile一个decode step，看是memory throughput接近峰值（正常）还是GPU完全空闲（调度问题）；(4)也可能是batch size太小——增大并发请求数或调整scheduler参数max_num_seqs；(5)Speculative Decoding：用draft模型填充GPU空闲计算能力。

**思考题3**（20分钟）：从这周学习中，你认为vLLM最精妙的设计决策是什么？最值得改进的地方是什么？

（自由思考，写下自己的真实想法）

---

## 第三小时：Week 18 总结（60分钟）

**完成下面的填空：**

```
vLLM框架源码核心知识地图：

1. 整体架构组件链（从HTTP请求到GPU执行）：
   API Server → ___ → ___ → Scheduler → ___ → ModelRunner → ___ → Sampler

2. Scheduler三队列：
   队列名称：___、___、___
   优先级：___
   preemption触发条件：___
   两种preemption策略：___ 和 ___

3. BlockManager核心操作：
   allocate()：调用时机 = ___，操作 = ___
   append_slots()：调用时机 = ___，检查 = ___
   free()：调用时机 = ___

4. Attention Backend forward()流程：
   第一步：___ （写KV到cache）
   第二步：prefill路径调用 ___ 函数
   第三步：decode路径调用 ___ 函数
   核心区别：prefill用___内存，decode用___内存

5. Speculative Decoding：
   加速原理：___
   保证输出等价的机制：___（rejection sampling）
   K值选择原则：___

6. vLLM vs SGLang核心差异：
   KV Cache管理：vLLM用___，SGLang用___
   Prefix Cache粒度：vLLM是___粒度，SGLang是___粒度
   默认Attention Backend：vLLM用___，SGLang用___

本周（框架源码精读）最大收获：_______________

源码精读对理解推理系统的帮助：_______________
```

---

## 下周预告
Week 19 进入SGLang深度精读：RadixCache radix tree的insert/match/evict操作，Overlap Scheduling机制，完整的Prefix Caching端到端trace，最终完成vLLM与SGLang的系统对比总结

