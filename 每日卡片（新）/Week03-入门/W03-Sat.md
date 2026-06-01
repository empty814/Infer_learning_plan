# Week 3 · 周六（6.14）：推理框架综合实操

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第1小时 Survey脑图+框架对比表 → 第2小时 vLLM/SGLang部署 → 第3小时 benchmark实测

## 今日目标
完成Survey脑图绘制，制作框架对比分析表，成功部署vLLM和SGLang并运行benchmark，记录真实的延迟和吞吐数据。

---

## 第一小时：脑图与分析表（60分钟）

### 任务1：LLM推理优化技术脑图（30分钟）

基于本周阅读的Survey (arxiv 2404.14294)，用纸笔或思维导图工具绘制三层分类脑图：

**脑图结构**：
```
LLM推理优化
├── 模型层面
│   ├── 量化（PTQ/QAT，GPTQ/AWQ/FP8，主要解决带宽瓶颈）
│   ├── 知识蒸馏（需重训，获得小而快的模型）
│   ├── 剪枝（LLM上效果有限）
│   └── 结构优化（MoE/SSM，改变模型结构本身）
├── 系统层面
│   ├── KV Cache管理（PagedAttention/RadixAttention）
│   ├── 批处理优化（Continuous Batching/Dynamic Batching）
│   ├── 注意力优化（Flash Attention，减少HBM访问）
│   └── 投机解码（小模型猜测+大模型验证）
└── 硬件层面
    ├── 算子融合（减少kernel launch和显存访问）
    └── 专用芯片（固定场景极致优化）
```

在每个技术节点旁标注：主要解决的瓶颈（带宽/算力/延迟/显存）。

### 任务2：三大框架对比分析表（30分钟）

填写以下对比表格（从本周阅读的文档中提取，不要凭空编造）：

| 维度 | vLLM | SGLang | TRT-LLM |
|------|------|--------|---------|
| 部署复杂度 | 低（pip install） | 低（pip install） | 高（需编译） |
| KV Cache管理 | PagedAttention | RadixAttention | 类似continuous |
| Prefix Cache | 有（block级别hash） | 有（Radix Tree，粒度细） | 有限支持 |
| 量化支持 | AWQ/GPTQ/FP8/GGUF等 | AWQ/GPTQ/FP8等 | FP8/INT8/INT4 |
| 模型兼容性 | 极广（HF生态） | 广 | 滞后（需官方适配） |
| 极致性能 | 中等 | 较高 | 最高（编译优化） |
| 灵活性 | 最高 | 高 | 低（编译限制） |
| 最适场景 | 快速迭代/生产通用 | 高吞吐/prefix复用 | 固定场景极致性能 |

---

## 第二小时：vLLM + SGLang 部署（60分钟）

### 任务3：安装和启动 vLLM（20分钟）

```bash
# 安装（如已安装可跳过）
pip install vllm

# 启动 vLLM 服务
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ \
  --quantization awq \
  --port 8000 \
  --gpu-memory-utilization 0.45

# 观察启动日志，记录以下信息：
# - 分配的GPU显存：___GB
# - KV Cache block数量：___
# - 支持的最大序列长度：___
```

### 任务4：安装和启动 SGLang（20分钟）

```bash
# 安装（如已安装可跳过）
pip install "sglang[all]"

# 启动 SGLang 服务
python -m sglang.launch_server \
  --model-path Qwen/Qwen2.5-7B-Instruct-AWQ \
  --quantization awq \
  --port 8001 \
  --mem-fraction-static 0.45

# 发送测试请求，验证服务正常
curl http://localhost:8001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
       "messages": [{"role": "user", "content": "你好"}],
       "max_tokens": 50}'
```

### 任务5：验证 prefix cache（20分钟）

连续发送两个具有相同前缀的请求到SGLang，验证缓存效果：

```python
import requests, time

url = "http://localhost:8001/v1/chat/completions"
system_prompt = "你是一个专业的AI助手，专注于解答技术问题。" * 20  # ~200 tokens

def send_request(user_msg):
    start = time.time()
    resp = requests.post(url, json={
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
        "max_tokens": 30
    })
    ttft = time.time() - start
    cached = resp.json().get("usage", {}).get("prompt_tokens_details", {})
    return ttft, cached

# 第一次请求（冷启动，无缓存）
t1, _ = send_request("什么是量化？")
print(f"第一次TTFT: {t1:.3f}s（无缓存）")

# 第二次请求（system prompt应该被缓存）
t2, _ = send_request("什么是蒸馏？")
print(f"第二次TTFT: {t2:.3f}s（有缓存）")
print(f"加速比: {t1/t2:.1f}x")
```

记录两次请求的TTFT，验证prefix cache的实际加速效果。

---

## 第三小时：Benchmark 实测对比（60分钟）

### 任务6：vLLM vs SGLang 性能对比（60分钟）

编写测试脚本，对两个框架做对比测试：

```python
import time, requests, statistics

def test_endpoint(base_url, model_name, n=10):
    prompt = "请详细解释什么是机器学习，包括监督学习、无监督学习和强化学习的区别，并各举一个实际应用例子。"
    results = []

    for i in range(n):
        start = time.time()
        resp = requests.post(f"{base_url}/v1/chat/completions", json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 200,
            "stream": False
        })
        elapsed = time.time() - start
        data = resp.json()
        tokens = data["usage"]["completion_tokens"]
        results.append({
            "total_time": elapsed,
            "tokens": tokens,
            "tpot_ms": elapsed / tokens * 1000
        })

    return {
        "avg_time": statistics.mean([r["total_time"] for r in results]),
        "avg_tokens": statistics.mean([r["tokens"] for r in results]),
        "avg_tpot_ms": statistics.mean([r["tpot_ms"] for r in results]),
        "throughput_tps": sum(r["tokens"] for r in results) / sum(r["total_time"] for r in results)
    }

# 预热请求
for url in ["http://localhost:8000", "http://localhost:8001"]:
    requests.post(f"{url}/v1/chat/completions", json={
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "messages": [{"role": "user", "content": "你好"}],
        "max_tokens": 10
    })

# 正式测试
model = "Qwen/Qwen2.5-7B-Instruct-AWQ"
vllm_result = test_endpoint("http://localhost:8000", model)
sglang_result = test_endpoint("http://localhost:8001", model)

print("=== 性能对比 ===")
for name, r in [("vLLM", vllm_result), ("SGLang", sglang_result)]:
    print(f"{name}: 平均耗时={r['avg_time']:.2f}s, "
          f"TPOT={r['avg_tpot_ms']:.1f}ms, "
          f"吞吐={r['throughput_tps']:.1f} tok/s")
```

将测试结果填入记录表：

| 框架 | 平均响应时间(s) | TPOT(ms/token) | 吞吐(tok/s) | 备注 |
|------|---------------|----------------|-------------|------|
| vLLM | | | | |
| SGLang | | | | |

**分析差异原因**（写2-3句话）：____

---

## 完成检查

- [ ] LLM推理优化三层分类脑图绘制完成（含每个技术节点的瓶颈标注）
- [ ] 三大框架对比表格填写完整
- [ ] vLLM成功安装并启动，记录显存和block数量
- [ ] SGLang成功安装并启动，测试请求正常返回
- [ ] prefix cache验证完成，记录两次TTFT数据
- [ ] benchmark脚本运行完成，记录vLLM vs SGLang性能数据
- [ ] 写出差异原因分析
