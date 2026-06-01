# Week 12 · 周六（8.16）：实操深化——时序图 + 计算 + Chunked Prefill实验

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第一小时画时序图 → 第二小时计算和分析 → 第三小时实验验证

## 今日目标
把本周学的Continuous Batching和Chunked Prefill用图表输出，完成关键指标计算，并通过实验验证理论

---

## 第一小时：画时序图（60分钟）

### 任务1：Static Batching时序图（20分钟）
画出以下场景的时序图：
- 4个请求，生成长度分别为10、20、50、100 tokens
- 横轴为token step（0到100）
- 纵轴为4个请求槽位（Slot 0-3）
- 用阴影标注每个请求的**padding浪费**区域
- 标注GPU有效利用率（有效token数 / 总token数）

**参考结果**：有效 = 180，总 = 400，利用率 = 45%

### 任务2：Continuous Batching时序图（20分钟）
同样的4个请求，连续批处理模式：
- 请求0在第10步结束后，立即插入新请求4（生成30 tokens）
- 请求1在第20步结束后，立即插入新请求5（生成40 tokens）
- 标注新请求加入的时间点
- 计算整个过程的GPU有效利用率（所有有效token / 所有计算token）

### 任务3：Chunked Prefill时序图（20分钟）
场景：1个8K tokens的prefill请求 + 5个正在decode的请求，chunk_size=2048

画时序线：
```
时间轴 →
[chunk1 35ms][decode 10ms][chunk2 35ms][decode 10ms][chunk3 35ms][decode 10ms][chunk4 35ms][decode 10ms]
```
- 标注无chunked和有chunked时，decode请求的P99 TPOT
- 标注TTFT的变化（完成整个8K prefill需要多少时间）

---

## 第二小时：计算分析（60分钟）

### 任务4：Chunk Size的TTFT/TPOT曲线计算（30分钟）
推导公式：给定 chunk_size=C，prompt_length=P=8192，decode请求数=D=5，每步decode_time=t_d=10ms，每步prefill时间 ∝ chunk_size。

填写以下表格：

| chunk_size | prefill轮次K | 总TTFT计算 | P99 TPOT | 评价 |
|------------|-------------|-----------|----------|------|
| 512 | | | | |
| 1024 | | | | |
| 2048 | | | | |
| 4096 | | | | |
| 8192（不拆）| | | 120ms+ | stall |

> 提示：TTFT ≈ K × (C对应的prefill时间 + decode_time)；P99 TPOT ≈ C对应的prefill时间

### 任务5：GPU利用率对比表（30分钟）
制作对比表：

| 方案 | GPU有效计算占比 | 适用场景 | 主要代价 |
|------|--------------|---------|---------|
| Static Batching | ~45% | 序列等长的batch | padding严重浪费 |
| Continuous Batching | ~85-95% | 混合长度请求流 | 更复杂的调度逻辑 |
| Chunked Prefill | ~90% | 有长prompt的场景 | TTFT略增 |
| Preemption(recompute) | 可能降低 | 显存紧张时 | 重算开销 |

---

## 第三小时：实验验证（60分钟）

### 任务6：Chunked Prefill实测（如果有GPU环境）（60分钟）

**Step 1：无chunked prefill基准**
```bash
python -m vllm.entrypoints.openai.api_server \
  --model <small_model> --port 8000
```

**Step 2：发送并发请求**
- 后台持续发送短请求（prompt 100 tokens，生成50 tokens）
- 中间时刻发送一个长prompt（8K tokens）
- 记录短请求在长prompt prefill期间的TPOT变化

**Step 3：开启chunked prefill重复实验**
```bash
python -m vllm.entrypoints.openai.api_server \
  --model <small_model> --port 8000 \
  --enable-chunked-prefill --max-num-batched-tokens 2048
```

**记录数据：**
| 场景 | 正常TPOT(ms) | 长prompt到达时P99 TPOT(ms) | 改善倍数 |
|------|------------|--------------------------|--------|
| 无chunked prefill | | | - |
| 有chunked prefill | | | |

**如无GPU环境**：阅读vLLM文档中 `--max-num-batched-tokens` 和 `--enable-chunked-prefill` 的说明，理解参数含义（30分钟），另30分钟用于整理本周笔记

---

## 完成Checklist
- [ ] Static Batching时序图画完，padding浪费区域标注清晰
- [ ] Continuous Batching时序图画完，新请求插入时间点标注正确
- [ ] Chunked Prefill时序图画完，TPOT改善效果清晰可见
- [ ] Chunk Size对比表填写完整
- [ ] 实验数据记录（或阅读文档完成）
- [ ] 能用2句话解释为什么chunked prefill能降低P99 TPOT
