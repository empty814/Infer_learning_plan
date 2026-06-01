# Week 19 · 周六（10.4）：专家阶段综合回顾 - 调度、分布式、算子开发、框架源码

> 预计时间：180分钟｜类型：综合回顾 + 闭卷自测

## 今日目标
闭卷回顾专家阶段两大模块（调度+分布式并行、算子开发+框架源码），查漏补缺，整理速查表

---

## 第一小时：调度与分布式并行回顾（60分钟）

### 闭卷自测（30分钟，先写答案再对照）

**Q1**：vLLM Scheduler三个队列的名称和优先级顺序？
**Q2**：Preemption的swap和recompute策略，各自的触发条件和优劣？
**Q3**：TP中MLP层如何切分（Column Parallel + Row Parallel）？为什么这样切可以减少通信？
**Q4**：Ring All-Reduce需要多少步？每步传输量是多少？总通信量公式？
**Q5**：PP的bubble ratio公式？如何用micro-batch减少bubble？

### 架构图练习（30分钟）

画出以下图（不看笔记）：

1. **vLLM从请求到响应的完整数据流**（标注各组件：API Server/AsyncLLMEngine/Scheduler/BlockManager/ModelRunner/Attention Backend）

2. **TP=4时一个Transformer层的切分和通信示意图**（MLP的Column+Row Parallel、Attention的head并行、All-Reduce位置）

3. **PP=4, micro-batch=8时的1F1B调度时序图**（标注bubble区域和steady state区域）

---

## 第二小时：算子开发与框架源码回顾（60分钟）

### 闭卷自测（30分钟，先写答案再对照）

**Q1**：Triton的program_id对应GPU硬件的什么概念？与CUDA的blockIdx什么关系？

**Q2**：GEMM tiling如何提升计算访存比？从O(1)到O(tile_size)的具体含义？

**Q3**：FlashAttention为什么能减少内存使用？从O(N^2)降到O(N)的核心思路？

**Q4**：vLLM从一个HTTP请求到返回响应，经过哪些核心组件？每个组件的职责？

**Q5**：SGLang的RadixCache为什么比hash-based prefix cache更灵活？

### 架构图练习（30分钟）

画出以下图（不看笔记）：

1. **Triton GEMM kernel的tiling示意图**（BLOCK_M × BLOCK_K × BLOCK_N，K维循环）

2. **FlashAttention的外循环（KV blocks）和内循环（Q blocks）结构**（标注SRAM中维护的m和l变量）

3. **SGLang RadixCache的树结构示例**（插入三个有公共前缀的序列后的完整树）

---

## 第三小时：速查表整理（60分钟）

**整理"专家阶段"核心速查表（动手写，不看笔记）：**

### 调度与KV Cache
| 概念 | 关键数字/公式 | 核心代码位置 |
|------|-------------|-------------|
| KV cache显存 = | 2 × num_layers × num_heads × head_dim × seq_len × dtype_size | vllm/core/block_manager.py |
| Block数计算 | gpu_memory × kv_ratio / block_size_in_bytes | BlockManager.__init__ |
| Preemption优先级 | running > swapped > waiting | vllm/core/scheduler.py |
| PP bubble ratio | (p-1)/(m+p-1)，m=micro-batch数，p=pipeline stages | - |
| Ring All-Reduce通信量 | 每GPU发送 ≈ 2×(N-1)/N × data_size ≈ 2D | - |

### 算子开发
| 优化场景 | 关键优化手段 | 核心指标 |
|---------|------------|---------|
| Memory-bound kernel | 增大BLOCK_SIZE、向量化、增加pipeline stages、融合操作 | Memory SOL% |
| Compute-bound kernel | 增大tile size、减少overhead、调整num_warps | Compute SOL% |
| 判断瓶颈方法 | NCU中比较Memory SOL% vs Compute SOL% | - |

### 框架源码关键接口
| 接口 | 位置 | 核心参数 |
|-----|------|---------|
| Scheduler._schedule_default() | vllm/core/scheduler.py | SchedulerBudget |
| BlockManager.allocate() | vllm/core/block_manager_v2.py | seq_group |
| ModelRunner.execute_model() | vllm/worker/model_runner.py | model_input, kv_caches |
| AttentionBackend.forward() | vllm/attention/backends/ | query, key, value, kv_cache, attn_metadata |

---

## 完成清单
- [ ] 能从记忆中说出vLLM完整数据流（8个组件）
- [ ] 能手画TP=4的MLP切分图和通信位置
- [ ] 能说出Flash Attention的分块策略和Online Softmax的两个维护变量
- [ ] 完成调度/算子/框架三部分速查表
- [ ] 标记出本次回顾中发现的所有遗忘点

---

## 明日预告
明天是专家阶段最终总结日：写出200字专家阶段总结，完成整个阶段的知识地图填空，并规划下一阶段的学习方向

