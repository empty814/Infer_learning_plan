# Week 19 · 周日（10.5）：专家阶段终极回顾 + 完整阶段总结

> 预计时间：180分钟｜类型：综合回顾 + 阶段总结
> 建议节奏：第一小时闭卷综合自测 → 第二小时深度思考 → 第三小时专家阶段总结

## 今日目标
写出200字专家阶段总结，完成整个阶段的知识地图填空，为进入实战阶段做好准备

---

## 第一小时：综合闭卷自测（60分钟）

**先不看任何笔记，独立回答（30分钟），然后对照笔记评分（30分钟）**

**Q1**：从vLLM接收到一个HTTP请求到GPU执行完毕，经过哪些核心组件？每个组件做什么？

**Q2**：Scheduler的三队列优先级机制为什么能防止已经开始的请求饥死？

**Q3**：PagedAttention的核心思想是什么？为什么对beam search特别有利？

**Q4**：Triton kernel开发的"黄金法则"是哪4条？为什么这个顺序重要？

**Q5**：FlashAttention相比标准attention节省了什么？Online Softmax需要维护哪两个变量？

**Q6**：TP=8时一次All-Reduce的总通信量是多少？和TP=2比较有什么规律？

**Q7**：SGLang的RadixCache和vLLM的APC，在前缀匹配粒度上有什么根本区别？

**Q8**：Speculative Decoding的加速比公式是什么？什么情况下会变慢？

不看答案，用300字描述LLM推理系统的整体架构（从用户请求到生成token的完整流程，涵盖调度/内存/计算三层）。

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：如果你要设计一个支持100万并发用户、延迟<100ms、模型为Llama-70B的LLM服务系统，你会如何规划架构？

> 参考思路：
> (1)模型并行：70B模型需要TP=8（8×A100），若需要更高吞吐则用DP（多个TP=8的实例）；(2)调度层：使用vLLM或SGLang，开启Chunked Prefill和Prefix Caching；(3)系统prompt共享：若有共同前缀，用RadixCache大幅减少prefill计算；(4)请求路由：带prefix affinity的负载均衡，将有相同前缀的请求路由到同一实例；(5)自动扩缩容：根据队列深度和GPU利用率动态调整实例数；(6)监控：TTFT/TPOT的P50/P99分位数，GPU利用率，KV cache命中率。

**思考题2**（20分钟）：在整个专家阶段学习过程中，哪个概念让你的理解发生了最大的"顿悟"？为什么它重要？

（自由思考，写下自己的真实想法）

**思考题3**（20分钟）：专家阶段结束后，你认为LLM推理系统还有哪些重要问题尚未解决？你最想深入研究哪个方向？

（自由思考，结合本阶段所学）

---

## 第三小时：专家阶段完整总结（60分钟）

**完成下面的知识地图填空：**

```
专家阶段（Week 12-19）核心知识地图：

=== 模块1：调度与KV Cache（Week 12-13）===

1. Continuous Batching（Orca）的核心思想：
   传统静态batching的问题：___
   解决方案：___
   关键机制：iteration-level scheduling（___级别调度）

2. vLLM三队列调度：
   waiting → running：触发条件 = ___（can_allocate成功）
   running → swapped：触发条件 = ___（资源不足时preemption）
   swapped → running：触发条件 = ___（can_swap_in成功）

3. Chunked Prefill的动机：
   问题：长prompt prefill导致___（TTFT和TPOT的tradeoff）
   解决：将prefill分成___，与decode batch混合执行
   好处：___更稳定

4. RadixAttention vs APC：
   vLLM APC：___粒度，___数据结构
   SGLang RadixAttention：___粒度，___数据结构
   SGLang的优势：___

=== 模块2：分布式并行（Week 14-15）===

5. Tensor Parallelism：
   MLP切分：第一个Linear___切，第二个Linear___切，中间___，最后___
   All-Reduce时机：___
   通信量公式：每GPU ≈ ___

6. Pipeline Parallelism：
   bubble ratio = ___（p=stages, m=micro-batches）
   减少bubble的方法：___
   1F1B调度的显存优势：___

7. 适用场景决策：
   单机多卡（NVLink）→ 优先___
   跨机（InfiniBand/PCIe）→ 优先___
   MoE模型 → 优先___

=== 模块3：算子开发（Week 16-17）===

8. Triton编程模型：
   program_id对应GPU硬件的___（类比CUDA的___）
   三类kernel的并行模式：
     Elementwise：___
     Reduction（Softmax/RMSNorm）：___
     GEMM：___

9. Flash Attention：
   问题：standard attention需要O(___) HBM访问（存储N×N矩阵）
   解决：分块处理，SRAM中维护___（最大值）和___（归一化因子）
   内存从O(N^2)降为O(___)

10. 性能优化方法论：
    判断瓶颈：比较NCU中___SOL%和___SOL%
    Memory-bound优化：___、___、___（至少3条）
    黄金法则：先___后优化，先___后优化

=== 模块4：框架源码精读（Week 18-19）===

11. vLLM完整调用链：
    API Server → ___ → ___ → Scheduler → ___ → ModelRunner → ___ → Sampler

12. BlockManager核心接口：
    allocate()：时机=___，操作=___
    append_slots()：时机=___，检查=___
    free()：时机=___

13. Attention Backend forward()三步骤：
    Step 1: ___ （写KV到cache）
    Step 2: prefill路径 → 调用 ___ 函数
    Step 3: decode路径 → 调用 ___ 函数

14. SGLang特色优化：
    RadixCache：解决___问题
    Overlap Scheduling：解决___问题
    FlashInfer Backend：优化___场景


专家阶段最大收获（200字自由书写）：
_______________________________
_______________________________

对LLM推理系统的整体认知变化：
_______________________________

下一阶段计划深入的方向：
_______________________________
```

---

## 专家阶段完结！
恭喜完成整个专家阶段（Week 12-19，共56天）的学习。你现在已经：
- 深度理解了LLM推理的调度、内存管理、分布式并行、算子优化四大核心模块
- 精读了vLLM和SGLang两个生产级推理框架的核心源码
- 建立了从用户请求到GPU计算的完整系统级视角

下一阶段将进入实战项目，将这些知识应用于真实的推理系统优化和开源贡献。

