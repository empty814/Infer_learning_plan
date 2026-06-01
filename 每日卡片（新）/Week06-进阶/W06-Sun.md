# Week 6 · 周日（7.6）：KV Cache优化综合思考 + 进阶阶段总结

> 预计时间：180分钟｜类型：综合总结

## 今日目标
通过综合思考题串联KV Cache优化全栈知识，完成Week 6和整个进阶阶段的系统性总结，明确后续继续学习的方向。

---

## 第一二小时：深度整合 + 总结（120分钟）

### 整理KV Cache优化技术全景图

基于本周五天学习，画出"KV Cache优化技术全景图"，按优化层次分类：

```
KV Cache 显存优化全景
│
├── 架构层面（训练时确定）
│   ├── GQA：减少KV heads数量（G倍节省，LLaMA-3-8B G=4）
│   └── MLA（Multi-head Latent Attention）：DeepSeek-V2/V3使用，进一步压缩KV维度
│
├── 系统层面（推理框架）
│   ├── PagedAttention：消除显存碎片（利用率从50%→95%，vLLM核心）
│   ├── Prefix Caching：跨批次复用共享前缀（RAG/多轮对话节省50-90%计算）
│   └── Prefix Sharing + Copy-on-Write：同批次共享（Beam Search等）
│
├── 精度压缩（量化）
│   ├── FP8 KV Cache：显存减半，精度损失<0.02 PPL
│   └── INT8/INT4 KV量化（KIVI等论文，精度损失更大但压缩更多）
│
└── KV 丢弃/稀疏化
    ├── StreamingLLM：sink tokens + 滑动窗口（流式对话场景）
    └── H2O：动态attention score追踪，重要token保留（长文档场景）
```

### 对比总结：各技术的适用场景边界

| 技术 | 解决的核心问题 | 最大收益场景 | 限制/代价 |
|------|-------------|------------|---------|
| GQA | KV heads过多 | 高并发推理（提升G倍并发能力）| 训练时确定，已有模型难以修改 |
| PagedAttention | 显存碎片 | 动态长度请求混合 | 实现复杂，非连续内存读取有轻微overhead |
| Prefix Caching | 重复计算shared前缀 | RAG/多轮对话（70%+收益）| 缓存管理开销，需要哈希匹配 |
| FP8 KV | KV Cache体积大 | 长上下文（2× context length）| Blackwell/Hopper硬件支持更好 |
| StreamingLLM | 超长序列推理OOM | 流式对话，只需最近上下文 | 中间信息永久丢失 |
| H2O | 长文档中重要信息被丢弃 | 长文档问答、关键信息提取 | 每步维护attention统计有开销 |

---

## 综合思考（30分钟）

**思考题1**：在生产环境中部署一个支持64K上下文的7B模型服务（单张5070Ti，16GB显存），需要组合哪些KV Cache优化技术？每种技术贡献多少显存节省？

> 参考思路：
> - 模型量化（必须）：AWQ INT4将权重从14GB降到4.5GB，剩余11.5GB给KV Cache
> - GQA（模型已有）：LLaMA-3-8B原生G=4，KV Cache已是MHA的1/4（不需额外操作）
> - FP8 KV Cache：在GQA基础上再减半，每token=64KB（128KB×1/2）
> - 64K tokens的KV Cache = 65536 × 64KB = 4 GB（在11.5GB预算内！）
>   （对比FP16 MHA需要：65536 × 512KB = 32GB，完全不可能）
> - PagedAttention：消除碎片，让实际可用的11.5GB尽量都被有效利用
> - 结论：AWQ + GQA + FP8 KV + PagedAttention 四技术组合，才能在16GB卡上实现64K上下文

**思考题2**：PagedAttention、Prefix Caching和H2O三种技术，哪些可以同时使用，哪些存在冲突？实际部署中如何组合？

> 参考思路：
> - PagedAttention + Prefix Caching：完全兼容，vLLM默认支持两者组合（--enable-prefix-caching）；Prefix Caching需要PagedAttention的Block机制来实现跨请求共享
> - PagedAttention + H2O：兼容，H2O的eviction决策在PagedAttention的Block层面执行（直接释放被驱逐token所在的Block）；但实现更复杂，需要按Block粒度做eviction决策
> - Prefix Caching + H2O：有一定冲突——Prefix Caching假设前缀永久有效可复用，H2O则可能驱逐前缀中的token；需要确保Prefix Cache中的Block被H2O标记为不可驱逐
> - 实际部署：通常用PagedAttention + Prefix Caching（vLLM内置），不用H2O（H2O需要自定义框架集成，社区方案不成熟）；H2O主要用于研究探索

**思考题3**：GQA将KV heads从32减少到8（G=4），这会影响模型的哪些能力？为什么大模型依然普遍采用GQA而非MHA？

> 参考思路：
> - 理论影响：减少KV heads相当于限制了模型能同时"关注"的信息视角数量；不同的attention heads在MHA中学习不同的关注模式，KV heads减少可能限制这种多样性
> - 实践观察：论文和大量实验显示，G=4到G=8时精度损失极小（PPL差距<0.1），特别是在7B+参数量的模型上；模型有足够的参数冗余来弥补KV heads减少带来的损失
> - 工程收益巨大：G=4时并发能力提升4倍、KV Cache显存减少75%，使得同样硬件能服务4倍以上的用户；这个工程收益远超可忽略的精度损失
> - 趋势：几乎所有新的大模型（LLaMA-3、Qwen2.5、Mistral、Gemma等）都采用GQA，MHA几乎被淘汰

---

## 进阶阶段总结（30分钟）

### Week 4-6 核心知识回顾

**Week 4（量化基础）**：
- 量化数学：____（对称/非对称公式，INT4范围）
- SmoothQuant：____（等价变换，激活outlier迁移到权重）
- GPTQ：____（逐列量化，Hessian误差补偿，group_size=128）

**Week 5（量化进阶）**：
- AWQ：____（salient channel保护，激活幅度判断重要性）
- FP8/FP4：____（E4M3/E5M2区别，Blackwell原生支持）
- 量化选型三问：____（显存/精度/batch大小）

**Week 6（KV Cache优化）**：
- KV Cache公式：____（写出公式，记住LLaMA-3-8B的单token=128KB）
- PagedAttention：____（Block Table，虚拟内存思想）
- GQA：____（G值含义，KV Cache节省G倍，并发能力提升G倍）
- StreamingLLM vs H2O：____（两者的核心区别和适用场景）

### 重要数字汇总

- LLaMA-3-8B每token KV Cache（FP16）：____ KB
- PagedAttention显存利用率：从约 ____% 提升到 >____%
- GQA G=4时KV Cache节省：____%
- FP8 KV Cache相比FP16 KV节省：____%
- StreamingLLM在10K tokens时节省KV Cache：约 ____%

### 认知提升记录

- 进入进阶阶段之前，我觉得LLM优化主要靠：____
- 学完3周进阶内容，我理解优化是多层次的：____
- 最难理解但最有价值的知识点：____
- 最想继续深入的方向：____

### 疑问与下一步计划

**还未学到但想学的方向**（从以下选3个排优先级）：

1. Flash Attention原理：IO-aware attention，分块计算减少HBM访问
2. 投机解码（Speculative Decoding）：小模型猜测+大模型验证，decode提速2-3倍
3. 分布式推理：Tensor Parallel / Pipeline Parallel，多卡部署大模型
4. 长上下文优化：RoPE外推、YaRN、LongRoPE
5. 框架源码深入：vLLM Scheduler、SGLang RadixAttention实现
6. 推理评测：如何系统性benchmark LLM推理系统

---

## 最终写作任务（如果还有时间）

用500字写一篇"给同学的LLM推理优化学习心得"，总结6周入门+进阶阶段的核心收获：

- 最重要的一个认知转变
- 最实用的一个工程技能
- 最惊喜的一个技术发现
- 对后来者的一条建议

恭喜完成6周LLM推理学习计划的进阶阶段！
