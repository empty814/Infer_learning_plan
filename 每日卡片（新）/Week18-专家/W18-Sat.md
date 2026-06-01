# Week 18 · 周六（9.27）：vLLM Speculative Decoding + SGLang架构走读

> 预计时间：180分钟｜类型：综合精读 + 架构分析

## 今日目标
精读vLLM Speculative Decoding的draft+verify循环实现，走读SGLang整体架构并与vLLM进行系统对比

---

## 第一小时：Speculative Decoding精读（60分钟）

### 精读材料（25分钟）
- vLLM源码：`vllm/spec_decode/spec_decode_worker.py`
- 相关文件：`draft_model_runner.py`、`batch_expansion.py`、`rejection_sampler.py`
- 论文：[Speculative Decoding (Leviathan et al., 2023)](https://arxiv.org/abs/2211.17192)

### 核心知识点（20分钟）
- **核心思想**：draft模型生成K个候选token → target模型一次前向验证K+1个位置 → 按接受率逐个判定 → 期望每次验证接受多个token，减少target前向次数
- **验证逻辑**：对位置i，比较P_target(token_i) vs P_draft(token_i)。若P_target >= P_draft，100%接受；否则以P_target/P_draft的概率接受
- **拒绝后处理**：在第一个被拒绝的位置，从修正分布 max(0, P_target - P_draft) / Z 中重采样一个token，后续draft token全部丢弃
- **加速比估算**：若平均K个draft中接受a个，则每次target前向产生a+1个token，加速比 ≈ (a+1) / (1 + K × draft_time / target_time)
- **数学保证**：接受/拒绝概率设计使得最终每个位置的token分布精确等于P_target，输出质量与纯target模型完全等价

### 小任务（15分钟）
计算不同接受率下的理论加速比（K=5，draft速度是target的10倍）：

| 平均接受率a | 每次target前向产出token | draft总时间 | 等效加速比 |
|-----------|----------------------|-----------|----------|
| 0个（全拒绝）| 1 | 0.5步target时间 | 1/(1+0.5) ≈ 0.67x（变慢） |
| 3个 | 4 | 0.5步target时间 | 4/1.5 ≈ 2.7x |
| 5个（全接受）| 6 | 0.5步target时间 | 6/1.5 = 4x |

---

## 第二小时：SGLang架构走读（60分钟）

### 精读材料（25分钟）
- SGLang源码：[github.com/sgl-project/sglang](https://github.com/sgl-project/sglang)，重点目录：`sglang/srt/`
- 架构文档：[SGLang Blog](https://lmsys.org/blog/2024-01-17-sglang/)
- 关注：Scheduler主循环（event_loop_normal）、RadixCache实现（mem_cache/radix_cache.py）

### 核心知识点（20分钟）
- **核心模块链**：HTTP Server → TokenizerManager → Scheduler → TpModelWorker → ModelRunner → Attention Backend (FlashInfer)
- **RadixAttention/RadixCache**：用Radix Tree管理KV cache前缀复用，支持任意前缀的精确匹配（精确到token粒度），相比vLLM的block粒度hash-based APC更灵活
- **FlashInfer Backend**：对decode场景深度优化，支持cascade attention（分级处理shared prefix和unique suffix），配合RadixCache使用效果更好
- **Overlap Scheduling**：GPU执行batch_i时，CPU异步准备batch_{i+1}的输入（tokenize、prefix matching、block分配），消除CPU准备阶段的GPU idle

### 画出模块关系图（15分钟）
```
HTTP Server (FastAPI)
    ↓
TokenizerManager (CPU: tokenize/detokenize，独立进程避免阻塞调度)
    ↓
Scheduler (event_loop_normal: RadixCache匹配 → 调度决策 → overlap准备下一batch)
    ↓
TpModelWorker (管理TP并行的GPU设备组)
    ↓
ModelRunner (构建输入tensor，区分prefill/decode)
    ↓
FlashInfer Attention Backend (decode优化kernel，支持paged/ragged tensor)
    ↓
返回 → DetokenizerManager → HTTP响应
```

---

## 第三小时：vLLM vs SGLang系统对比（60分钟）

### 制作完整对比表（30分钟）

| 维度 | vLLM | SGLang |
|------|------|--------|
| 调度策略 | 三队列优先级（running>swapped>waiting） | Overlap scheduling + 激进continuous batching |
| KV Cache管理 | BlockManager，block粒度logical/physical映射 | RadixCache，radix tree，token粒度前缀匹配 |
| Prefix Cache | Hash-based APC，按block_size对齐 | RadixAttention，任意长度前缀自动复用 |
| Attention Backend | FlashAttention（默认，通用性好） | FlashInfer（默认，decode极致优化） |
| Speculative Decoding | 完整实现（多种draft策略） | 支持但优化较少 |
| 模型支持 | 100+模型架构，生态广 | 核心模型深度优化 |
| 分布式 | TP/PP/EP全支持 | TP为主，PP支持中 |
| 特色功能 | LoRA/多模态/量化全面 | 结构化输出/前端DSL/RadixCache |

### 工程tradeoff分析（20分钟）
- **vLLM选择FlashAttention**：生态成熟、bug少、硬件兼容好，但decode性能非最优
- **SGLang选择FlashInfer**：decode极致优化、配合RadixCache天然，但维护成本高、硬件限制多
- **vLLM block-level prefix cache**：实现简单、内存对齐好，但block内碎片浪费
- **SGLang token-level radix cache**：精确零浪费，但树维护开销高、实现复杂

### 适用场景总结（10分钟）
- **选vLLM**：生产环境首选、需要多模型/多功能支持、团队需要稳定可维护的系统
- **选SGLang**：极致吞吐需求、大量前缀复用场景（agent/RAG/多轮对话）、团队有能力深度定制

---

## 完成清单
- [ ] 理解Speculative Decoding的rejection sampling数学原理
- [ ] 能描述vLLM spec decode worker的主循环（draft→expand→verify→accept/reject）
- [ ] 画出SGLang的完整模块关系图
- [ ] 完成vLLM vs SGLang对比表（8个维度）
- [ ] 能说明两个框架各自的工程tradeoff和适用场景

---

## 明日预告
明天是Week 18综合回顾：闭卷复习vLLM完整调用链，完成框架源码模块总结填空

