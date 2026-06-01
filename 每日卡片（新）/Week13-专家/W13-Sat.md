# Week 13 · 周六（8.23）：实操深化——演进图 + 对比表 + Scheduler实验观察

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第一小时画图梳理 → 第二小时对比分析 → 第三小时实验观察

## 今日目标
把本周学的调度技术演进全部用图表输出，完成多轮对话cache命中率计算，并通过实验验证scheduler行为

---

## 第一小时：技术演进全景图（60分钟）

### 任务1：技术演进时间轴（25分钟）
画一条横向时间轴（2022-2024），标注每个技术的论文年份和核心创新：
- 2022: Orca → Continuous Batching（解决padding浪费）
- 2023: Sarathi → Chunked Prefill（解决stall问题）
- 2024 Q1: SGLang → RadixAttention（解决前缀冗余计算）
- 2024 Q2: DistServe/Splitwise → Disaggregated Inference（解决混合部署效率低）
- 2024 Q3: Mooncake → KV Cache中心化存储（解耦存储和计算）

### 任务2：完整对比表（35分钟）
填写以下表格（不看笔记，填完再对照）：

| 技术 | 解决的问题 | 核心方法 | 引入的新挑战 | 代表系统 |
|------|-----------|---------|-------------|---------|
| Static Batching | - | 凑齐一批处理 | padding浪费 | 早期框架 |
| Continuous Batching | | | | Orca/vLLM |
| Chunked Prefill | | | | Sarathi |
| Prefix Caching | | | | SGLang |
| Disaggregated | | | | DistServe/Mooncake |

参考答案（对照用）：
| 技术 | 解决的问题 | 核心方法 | 引入的新挑战 |
|------|-----------|---------|-------------|
| CB | padding浪费 | iteration-level调度 | 长prefill stall |
| CP | prefill stall | 拆分prefill为chunks | TTFT增大 |
| Prefix Cache | 前缀重复计算 | radix tree管理KV | 缓存管理复杂 |
| Disaggregated | 硬件利用率低 | Prefill-Decode分离 | 网络传输延迟 |

---

## 第二小时：多轮对话Cache命中率计算（60分钟）

### 任务3：计算10轮对话的cache节省（30分钟）
假设每轮用户消息100 tokens，助手回复200 tokens，填写以下表格：

| 对话轮次 | 总输入tokens | 可复用tokens | Cache hit rate | 节省的prefill比例 |
|---------|------------|------------|----------------|----------------|
| 第1轮 | 100 | 0 | 0% | 0% |
| 第2轮 | 400 | 300 | | |
| 第5轮 | 1600 | 1500 | | |
| 第10轮 | 2800 | 2700 | | |

计算10轮对话总共节省了多少prefill计算量（%）：
- 无cache总prefill = sum(每轮总输入) = ___
- 有cache总prefill = sum(每轮需要计算的tokens) = ___
- 节省比例 = ___

### 任务4：KV Cache传输时间分析（30分钟）
对比本地vs分布式KV Cache的访问延迟：

| 访问方式 | 延迟量级 | 带宽 | 对decode TPOT的影响 |
|---------|---------|------|------------------|
| 本地GPU HBM | ~1μs | 2TB/s(A100) | 可忽略 |
| 同节点CPU内存(swap) | ~10μs | 64GB/s(PCIe) | 约+几ms |
| 跨节点RDMA | ~5-10μs | 25GB/s | 约+几十ms |
| 中心化存储(Mooncake) | ~10-50μs | 需要预取 | 需要流水线隐藏 |

分析：什么规模的部署才值得使用Mooncake的中心化存储方案？

---

## 第三小时：vLLM Scheduler实验观察（60分钟）

### 任务5：观察Scheduler行为（60分钟）

**Step 1：启动vLLM（debug模式）**
```bash
python -m vllm.entrypoints.openai.api_server \
  --model <small_model> --port 8000 \
  --log-level debug \
  --gpu-memory-utilization 0.5  # 故意限制显存以触发preemption
```

**Step 2：发送并发请求观察正常调度**
```bash
for i in {1..3}; do
  curl -X POST http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"<model>","prompt":"Tell me a long story...","max_tokens":200}' &
done
```

**Step 3：从日志中找到以下信息**
- 每个iteration处理了多少prefill tokens和decode tokens
- 请求从waiting到running的等待时间
- 是否有请求被swap/recompute

**如无GPU环境**（备选）：阅读vLLM源码 `tests/core/test_scheduler.py`，理解scheduler的单元测试如何构建测试场景（对应分析实际行为）

**记录要点：**
| 观察指标 | 实验值 | 与理论的一致性 |
|---------|-------|-------------|
| waiting队列长度变化 | | |
| preemption是否触发 | | |
| 每iteration token数 | | |

---

## 完成Checklist
- [ ] 技术演进时间轴画完，5个技术都标注了年份和核心创新
- [ ] 对比表填写完整，能说清每个技术的"问题-方案-代价"三元组
- [ ] 多轮对话cache命中率表格计算正确
- [ ] 实验日志分析完成（或阅读测试代码完成）
- [ ] 能用1分钟口述从Static Batching到Disaggregated Inference的完整演进脉络
