# Week 19 · 周四（10.2）：框架源码总结 - vLLM vs SGLang工程对比

> 预计时间：60分钟｜类型：综合总结

## 快速回顾（5分钟）
**Q：为什么prefix caching用hash而不是直接比较token序列？**

> (1)效率：hash是O(1)查找（hash table），直接比较token序列是O(n)；(2)空间：存储hash值（几个字节）比存储完整token序列（可能数千个token_id）节省内存；(3)渐进匹配：hash包含前缀信息（chain hash），后一个block的hash依赖前面所有block的内容，确保语义完整性，防止不同内容碰撞到相同hash（概率极低）。

---

## 精读材料（20分钟）
- 回顾Day 120-129（本阶段vLLM+SGLang全部内容）
- vLLM文档：[docs.vllm.ai](https://docs.vllm.ai/)
- SGLang文档：[sgl-project.github.io](https://sgl-project.github.io/)
- **重点梳理**：两个框架的核心设计差异和工程tradeoff，以及适用场景分析

---

## 核心知识点（15分钟）

**vLLM vs SGLang 核心设计对比：**

| 维度 | vLLM | SGLang |
|------|------|--------|
| 调度策略 | 三队列优先级（running>swapped>waiting） | Overlap scheduling + 激进continuous batching |
| KV Cache管理 | BlockManager，physical/logical block映射 | RadixCache，radix tree |
| Prefix Cache | Hash-based APC，block粒度 | RadixAttention，token粒度 |
| Attention Backend | FlashAttention（默认） | FlashInfer（默认，decode优化极致） |
| Speculative Decoding | 完整实现（多种draft策略） | 支持但优化较少 |
| 生态与兼容性 | 100+模型，广泛集成，社区大 | 核心模型深度优化，前端DSL特色 |

**工程tradeoff核心洞察：**
- vLLM优先广度（模型兼容性、功能完整）→ 适合生产稳定性要求高的场景
- SGLang优先深度（decode性能极致、prefix复用精确）→ 适合有大量前缀复用的高性能场景

---

## 小任务（10分钟）
分析适用场景选型（文字回答）：

**场景1**：部署一个服务多种LLM的API平台，需要支持20+不同模型，团队规模有限。
> 选vLLM。理由：模型兼容性广（100+架构），文档完善，社区支持好，团队维护成本低，功能（LoRA/量化/多模态）覆盖全面。

**场景2**：部署一个RAG系统，每个请求都有相同的长system prompt（约2000 token），后接不同的用户问题，追求最低TTFT。
> 选SGLang。理由：相同system prompt会被RadixCache高效复用（token粒度精确匹配），大量节省prefill计算，TTFT显著降低。FlashInfer backend对decode阶段也有极致优化。

---

## 自测（5分钟）
**问题1**：如果你要部署一个多轮对话服务（大量用户共享相同system prompt），选哪个框架？为什么？

> 两者都可以，但SGLang更优。(1)多轮对话场景，不同请求共享system prompt + 对话历史前缀，SGLang的RadixCache自动识别并复用任意长度的公共前缀（token粒度），大幅减少TTFT；(2)vLLM的APC也能复用system prompt（block粒度），但对变长对话历史前缀的复用能力不如radix tree灵活；(3)如果需要LoRA或多模态等vLLM独有功能，则选vLLM。

**问题2**：从源码贡献角度，哪个框架更容易上手？为什么？

> vLLM更容易上手：(1)代码量大但模块化清晰，各层职责明确（Scheduler/BlockManager/ModelRunner/Backend各司其职）；(2)文档完善，贡献指南详细，good-first-issue标签丰富；(3)社区活跃（2000+ contributors），PR review响应快；(4)测试覆盖率高，改动后容易验证。SGLang代码更紧凑但耦合度高，适合有经验的贡献者。

---

## 明日预告
明天是代码贡献准备日：了解开源项目PR流程，搭建vLLM本地开发环境，浏览good first issues

