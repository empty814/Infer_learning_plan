# Week 11 · 周六（8.9）：进阶阶段综合回顾与实操

> 预计时间：180分钟｜类型：综合实操

## 今日目标
- 完成投机解码各方案的完整对比大表
- 完成进阶阶段（量化+KV Cache+Attention+投机解码）闭卷快问快答
- 完成进阶阶段综合实验记录
- 画出进阶阶段全景知识图

---

## 第一小时（60分钟）

### 任务1：投机解码全方案完整对比表（30分钟）

填写完整表格（不看笔记，填完再核查）：

| 方法 | Draft来源 | 无损? | 需训练? | 额外显存 | 最佳场景 | 加速比(batch=1) | 劣势 |
|------|----------|------|--------|---------|---------|--------------|-----|
| 经典投机 | | | | | | | |
| Medusa-1 | | | | | | | |
| Medusa-2 | | | | | | | |
| EAGLE | | | | | | | |
| EAGLE-2 | | | | | | | |
| MTP | | | | | | | |
| Lookahead | | | | | | | |

> 参考答案：
> 经典投机：独立小模型 | 是 | 否 | 完整小模型(0.5-2GB) | 有配套小模型 | 1.5-3x | 需要配套小模型
> Medusa-1：Target额外Head | 近似 | 需训Head | ~0.5-1GB | 已有模型可训练 | 1.8-2.5x | 不严格无损
> Medusa-2：Target额外Head | 是 | 全量微调 | ~0.5-1GB | 精度要求高 | 2.0-2.8x | 训练成本高
> EAGLE：Feature级Draft网络 | 是 | 训Draft网络 | ~400MB | 追求高加速比 | 2.5-3.5x | 需训练，与Target绑定
> EAGLE-2：动态Feature Draft | 是 | 训Draft网络 | ~400MB | 追求最高加速比 | 3.0-4.0x | 同EAGLE，额外树构建
> MTP：预训练时内置 | 是 | 预训练内置 | Head参数极小 | 新训练模型 | 1.5-2.5x | 只适用新训练模型
> Lookahead：N-gram+Jacobi | 是 | 否 | 无 | 翻译/摘要/代码 | 1.0-3x | 场景依赖，开放对话几乎无效

### 任务2：关键数字记忆（30分钟）

**从记忆（不看笔记）填写以下数字**，完成后核查：

**量化模块**：
- INT4量化一个7B模型的大小 = ____
- AWQ的核心思想（一句话）：____
- GPTQ使用的数学工具：____
- FP8 E4M3的格式：____ sign + ____ exponent + ____ mantissa

**KV Cache模块**：
- KV Cache公式：2 × ____ × ____ × ____ × ____ × batch × dtype_bytes
- PagedAttention将显存利用率从____提升到____
- GQA(4组)比MHA的KV Cache小____倍
- MLA(d_latent=512,d_rope=64)比MHA(128heads,d128)小____倍

**Attention优化模块**：
- 标准Attention IO复杂度：O(____)
- FA IO复杂度：O(____)
- N=8192,d=128,FP16时，单head标准attention IO ≈ ____MB
- FA v2在A100上的硬件利用率：____

**投机解码模块**：
- 加速比公式：E = ____
- α=0.7, K=5时的理论加速比：____
- EAGLE-2在Vicuna-7B上的实测加速：____
- 投机解码在batch≥____时收益趋零

---

## 第二小时（60分钟）

### 任务3：进阶阶段闭卷快问快答（60分钟）

以下10题先闭卷回答（写在纸上），再对照笔记核查：

**Q1**：一句话总结FlashAttention的核心insight是什么？

**Q2**：投机解码的理论加速比公式是什么？α=0.8, K=5时约多少倍？

**Q3**：MTP和Medusa的本质区别是什么？如果已有一个训好的模型，该选哪个？

**Q4**：PagedAttention解决了什么问题？没有它KV Cache的利用率是多少？

**Q5**：Flash Decoding沿什么维度并行？为什么标准FlashAttention在decode时需要它？

**Q6**：EAGLE为什么比经典投机解码有更高的接受率？

**Q7**：KV Cache三个优化维度是什么？每个维度各列举一个方法。

**Q8**：Token eviction方法（如SnapKV）和KV Cache量化（如KIVI）的本质区别？

**Q9**：为什么大batch时（batch≥16）投机解码收益趋零？从算术强度角度解释。

**Q10**：如果面试官问"你了解哪些LLM推理加速技术"，用1分钟回答（涵盖量化、KV Cache、Attention、投机解码各一个关键点）。

> 参考要点（Q10示例）：量化层面：AWQ通过保护1%的显著权重通道实现近乎无损的INT4量化，模型压缩4x；KV Cache层面：PagedAttention借鉴OS虚拟内存的分页思想，将利用率从50%提到95%，GQA/MLA从架构层面压缩KV；Attention计算层面：FlashAttention通过tiling在SRAM内完成计算，IO从O(N²)降到O(N²d²/M)，Flash Decoding解决decode并行度问题；推理加速层面：投机解码将多步memory-bound的decode合并为一次compute-bound的验证，EAGLE-2等方案可实现3-4x无损加速。这些技术正交可叠加，实际部署需根据硬件和场景组合使用。

---

## 第三小时（60分钟）

### 任务4：进阶阶段全景知识图（40分钟）

画出以"大模型推理加速"为中心的进阶阶段完整知识图（四大模块）：

```
                   大模型推理加速
                        |
    ┌───────────────────┼───────────────────┐
    ↓                   ↓                   ↓                   ↓
  量化                KV Cache           Attention优化      投机解码
    │                   │                   │                   │
  ├─AWQ               ├─分配策略           ├─FA v1/v2/v3       ├─经典方案
  │  (保护显著通道)    │  ├─PagedAttention  │  (Tiling+IO↓)     │  (独立小模型)
  │                   │  └─Prefix Caching  │                   │
  ├─GPTQ              │                   ├─Flash Decoding     ├─Medusa
  │  (Hessian误差补偿)  ├─压缩策略           │  (split-K,decode)  │  (Target额外Head)
  │                   │  ├─KV量化(FP8/INT4)│                   │
  └─FP8量化           │  └─Token Eviction  └─MLA              ├─EAGLE/EAGLE-2
     (模型推理量化)     │     (SnapKV等)       (架构级,57x压缩)   │  (Feature-level Draft)
                      │                                       │
                      └─架构层面                              ├─MTP
                         ├─GQA (4-16x)                       │  (预训练内置)
                         └─MLA (57x)                         │
                                                             └─Lookahead
                                                                (N-gram,零成本)
```

在图中标注每个方法的关键收益数字，形成一张速查卡片。

### 任务5：综合对比分析（20分钟）

**分析题**：假设你要为一家AI公司设计LLM推理系统，要求：
- 模型：Llama-3-70B（现有模型，不重训）
- 硬件：4张A100 80GB（共320GB显存）
- 业务：在线对话服务，平均并发10请求，每请求输出500 token
- 目标：最小化P90延迟（即90%请求的延迟），同时维持合理吞吐

请设计完整的优化方案（量化+KV Cache+Attention+投机解码各选一个）并估算优化后与基础方案的性能差异。

> 参考方案设计：
> 量化：Llama-3-70B-AWQ INT4（70B→约35GB，2张A100可放下）
> KV Cache：开启PagedAttention（vLLM默认）+ 如果有重复prefix则开启Prefix Caching；GQA（LLaMA-3已有8 KV heads）
> Attention：vLLM默认使用FA v2（prefill快），Flash Decoding（decode快）
> 投机解码：经典投机 + Llama-3-8B作为Draft（同系列，接受率高），并发10时投机仍有收益（batch≈10，未达到收益消失的阈值16）
> 估算：量化减少每token前向时间约2x，投机解码在α=0.7, K=5时约2x，综合效果约4x P90延迟下降（从~30s降到~7s生成500 token）

---

## 完成检查
- [ ] 投机解码7方案完整对比表（不看笔记填写+核查）
- [ ] 关键数字记忆（4个模块的核心数字）
- [ ] 闭卷快问快答10题（完成后核查）
- [ ] 进阶阶段全景知识图（四大模块+方法+关键收益数字）
- [ ] 综合对比分析（Llama-3-70B完整优化方案设计）
