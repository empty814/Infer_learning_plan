# Week 7 · 周日（7.13）：Prefix Caching实验 + 综合总结

> 预计时间：180分钟

---

## 实验任务（90分钟）

### Prefix Caching实测：量化TTFT收益

**目标**：对比启用/未启用prefix caching时，相同system prompt的10个请求的TTFT差异

**环境准备**：
```bash
# 确保vLLM已安装
pip install vllm>=0.4.0
```

**配置A（无prefix caching）**：
```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --max-model-len 4096 \
  --port 8000
```

**配置B（启用prefix caching）**：
```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct \
  --max-model-len 4096 \
  --enable-prefix-caching \
  --port 8001
```

**测试脚本**：
```python
import time, requests

# 约2000 token的固定system prompt（可用重复文本填充）
system_prompt = "你是一个专业的AI助手。" * 200  # 约400字 ≈ 200 token，可适当增加

user_messages = [
    f"请简单介绍人工智能的发展历史，第{i}个问题。"
    for i in range(10)
]

for port, name in [(8000, "无Prefix Caching"), (8001, "有Prefix Caching")]:
    print(f"\n=== {name} ===")
    for i, user_msg in enumerate(user_messages):
        start = time.time()
        resp = requests.post(
            f"http://localhost:{port}/v1/completions",
            json={
                "prompt": f"{system_prompt}\n用户：{user_msg}\n助手：",
                "max_tokens": 1,  # 只要第一个token的延迟
                "temperature": 0
            }
        )
        ttft = time.time() - start
        print(f"  Request {i+1}: TTFT = {ttft*1000:.0f}ms")
```

**数据记录表格**（实验后填写）：

| 请求编号 | 无Prefix Caching TTFT (ms) | 有Prefix Caching TTFT (ms) | 加速比 |
|---------|--------------------------|--------------------------|------|
| Request 1 | | | 1.0x（基准）|
| Request 2 | | | |
| Request 3 | | | |
| Request 5 | | | |
| Request 10 | | | |
| **平均（2-10）** | | | |

**预期观察**：
- 无prefix caching：10个请求TTFT应基本相同
- 有prefix caching：Request 1与无prefix caching相同（cache为空），Request 2-10应显著降低
- 理论节省：system_prompt_tokens / total_prompt_tokens

**如果当前没有GPU环境**：记录理论分析——设system prompt = 2000 token，user = 100 token，分析第1个请求、第2个请求的预期行为。

---

## 综合思考（30分钟）

**问题1**：MLA、GQA、FP8 KV Cache、Prefix Caching这四种方法从不同层面优化KV Cache，假设全部叠加使用，请估算在DeepSeek-V2规格模型（64层，128 Q heads，d_head=128）上，seq=8K、batch=1时的总KV Cache大小，并与原始MHA FP16对比。

> 参考思路：原始MHA FP16 = 64KB × 64层 × 8192 = 32GB。加GQA(→MLA，实际57x压缩) ≈ 562MB。加FP8（再2x压缩）≈ 281MB。Prefix Caching不减少存储量，只是让相同前缀的block在多个请求间共享，减少重复计算。最终KV Cache约281MB，相比32GB压缩约114倍（在整个serving系统层面）。

**问题2**：Token eviction方法（如SnapKV）在需要精确recall的RAG场景中是否适用？请分析其局限性，并说明有哪些替代方案。

> 参考思路：Token eviction在RAG场景中有明显局限——如果查询相关的文档chunk恰好被evict，召回质量会显著下降。eviction是基于attention pattern判断重要性的，但某些关键信息可能在prefill时获得较低attention分数（如数字、专有名词）。替代方案：(1) 使用FP8/INT4量化代替eviction（保留所有信息，只降低精度）；(2) 使用更长context window的模型（如128K context）配合prefix caching；(3) 将RAG文档分成多个短segment，每次只加载相关segment的KV Cache。

**问题3**：假设你要在硬件资源有限的情况下（单张消费级GPU，如RTX 4090 24GB）部署一个支持8K上下文的7B模型服务，需要同时服务3个并发用户，请设计一套KV Cache优化方案并估算显存占用。

> 参考思路：7B模型FP16 = 14GB。剩余24-14 = 10GB给KV Cache。3个并发×8K seq的原始KV Cache = 3×（对于LLaMA-3-8B：4KB/layer×32层×8192 token）= 3×1GB = 3GB（GQA已有4x压缩）。10GB对3GB已够，但如果要增加并发或序列长度，可叠加使用INT4量化（再4x压缩，KV Cache降至750MB）。方案：AWQ INT4量化模型（7GB）+ PagedAttention + FP8 KV Cache（如支持），总计7GB + 约1.5GB KV Cache = 8.5GB，24GB显存绰绰有余。

---

## Week 7 总结（30分钟）

请完成以下填空框架（答完再对照本周笔记）：

**本周核心概念**：
- KV Cache优化的三个维度：____、____、____
- KIVI的非对称量化：Key用____量化，Value用____量化，原因是____
- SnapKV的selection时机：____（在什么时候做一次selection？之后如何使用？）
- FP8的两种格式：E4M3的特点是____，KV Cache选它的原因是____
- Prefix Caching的收益公式：____

**重要数字**：
- FP16→FP8：显存节省____倍
- FP16→INT4（KIVI）：显存节省____倍
- GQA（4组）vs MHA：KV Cache节省____倍
- MLA（d_latent=512）vs MHA（128heads×d128）：压缩约____倍
- Prefix Caching的实际TTFT改善（典型值）：____

**本周最重要的认知**：
- （用1-2句话描述这周最大的收获或认知变化）

**本周疑问**：
- （记录仍未理解的问题，下周继续探索）

---

> 参考答案（仅供核对）：
> 三维度：分配策略、压缩策略、架构层面
> KIVI：Key per-channel，Value per-token；因为两者outlier分布特性不同
> SnapKV：prefill结束后一次性做selection，之后生成阶段只保留selected KV + 滑动窗口
> E4M3：4指数3尾数，精度更高；选它因为KV范围有限但attention计算对精度敏感
> Prefix Caching收益 = 跳过的prefix tokens的prefill时间
> 数字：FP8省2x；INT4省4x；GQA(4组)省4x；MLA约57x；Prefix Caching典型改善60-80%
