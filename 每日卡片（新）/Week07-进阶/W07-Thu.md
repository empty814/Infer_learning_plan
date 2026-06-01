# Week 7 · 周四（7.10）：KV Cache优化三维度总结

> 预计时间：60分钟｜类型：系统梳理

## 今日目标
建立KV Cache优化的完整知识框架，能从分配/压缩/架构三个维度归类所有方法，理解它们的正交性

---

## 快速回顾（5分钟）

**问题**：FP8 KV Cache是"在线量化"，这意味着什么？与离线量化相比有什么优缺点？

> 在线量化指运行时直接将FP16的KV值cast为FP8存入cache，读取时再cast回FP16计算。优点：不需要校准数据、不需要离线处理、任何模型都能直接使用。缺点：每次存取有cast的额外开销（很小），且没有校准可能不如离线量化精确。

---

## 精读材料（20分钟）

- 回顾本周和上周学过的各方法（PagedAttention、Prefix Caching、FP8/KIVI量化、SnapKV、GQA、MLA）
- **只需读**：每个方法笔记的"核心知识点"部分（不需要重读动手任务）
- 重点关注：每种方法解决的是"分配/压缩/架构"中的哪个维度？

---

## 核心知识点（15分钟）

- **分配策略**：解决"如何高效管理KV Cache显存"——PagedAttention（非连续block，利用率50%→95%），Prefix Caching（跨请求复用prefix，TTFT降60-80%）
- **压缩策略**：解决"如何减少每个token的KV Cache大小"——FP8/INT4量化（2-4倍压缩），Token Eviction（H2O/SnapKV，固定显存上限）
- **架构层面**：解决"如何从模型设计上减少KV Cache"——GQA（KV heads减少G倍），MLA（低维latent存储，约60倍压缩）
- **三维度正交**：可以同时使用，如GQA模型 + PagedAttention + FP8量化，理论上叠加收益
- **Token eviction vs 量化的本质区别**：eviction减少token数（信息永久丢失），量化降低精度（信息都在但有误差）

---

## 小任务（10分钟）

**填空练习**：以下每种方法属于哪个维度？PagedAttention（____）、KIVI INT4（____）、GQA（____）、SnapKV（____）、Prefix Caching（____）、MLA（____）、FP8 runtime cast（____）

> 参考答案：PagedAttention（分配）、KIVI INT4（压缩-量化）、GQA（架构）、SnapKV（压缩-eviction）、Prefix Caching（分配）、MLA（架构）、FP8 runtime cast（压缩-量化）。

---

## 自测（5分钟）

**问题1**：PagedAttention、GQA、FP8量化这三种方法可以同时使用吗？为什么？

> 三者全部可以同时使用，因为它们优化的维度不同且互不冲突。GQA在模型架构层面减少KV head数量，FP8在存储层面减少每个值的字节数，PagedAttention在内存管理层面提高显存利用率。vLLM默认就是三者结合使用。

**问题2**：在线服务场景中（大量请求共享相同system prompt、需要低延迟、单卡部署），你会推荐哪些KV Cache优化组合？

> 推荐：(1) GQA架构模型（如LLaMA-3）；(2) 开启Prefix Caching，大幅降低重复system prompt的TTFT；(3) PagedAttention（vLLM默认）；(4) FP8 KV Cache（如果硬件支持H100/L40S）。这个组合在低延迟和高吞吐间取得最佳平衡。

---

## 明日预告
明天初步了解MLA（Multi-head Latent Attention）——DeepSeek-V2中实现约60倍KV Cache压缩的架构级方案。
