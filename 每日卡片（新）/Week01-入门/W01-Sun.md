# Week 1 · 周日（6.1）：部署实验 + 调参 + Week 1 总结

> 预计时间：180分钟｜类型：动手实验 + 综合总结
> 建议节奏：第1小时部署+基准测试 → 第2小时调参实验 → 第3小时综合思考+写总结

## 今日目标
在本机成功部署并测量真实延迟，完成三组调参实验，用Week总结检验自己的理解盲点

---

## 第一小时：部署 + 基准测试（60分钟）

### 实验0：启动推理服务（15分钟）
```bash
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-7B-Instruct-AWQ \
  --quantization awq \
  --gpu-memory-utilization 0.92 \
  --max-model-len 4096 \
  --port 8000
```
备选（vLLM不可用时）：
```bash
./llama-server -m qwen2.5-7b-instruct-q4_k_m.gguf -ngl 99 -c 4096
```

### 实验1：基准延迟测量（45分钟）
```bash
# 短prompt（约100 tokens输入，256 tokens输出）
curl -w "\nTTFB: %{time_starttransfer}s, Total: %{time_total}s\n" \
  http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen2.5-7B-Instruct-AWQ",
       "messages":[{"role":"user","content":"请用200字解释什么是Transformer"}],
       "stream":true,"max_tokens":256}'

# 长prompt（约1000 tokens输入）
# 准备一段长文本作为输入内容
```

**记录数据（必须填写）：**
| 测试场景 | TTFT (ms) | TPOT (ms/token) | 速度 (tok/s) | 理论值 (tok/s) | 实测/理论 |
|---------|-----------|-----------------|--------------|---------------|---------|
| 短prompt |  |  |  | 256 |  |
| 长prompt |  |  |  | 256 |  |

---

## 第二小时：调参实验（60分钟）

### 实验2：max_model_len对显存的影响（20分钟）
分别用 2048 / 4096 / 8192 启动，每次启动后运行 `nvidia-smi` 记录显存：

| max_model_len | 显存占用(GB) | 增量 |
|---------------|------------|------|
| 2048 | | |
| 4096 | | |
| 8192 | | |

> 预期：每翻倍约增加 2×32×4096×max_len×1×2B ≈ 0.5GB × 倍数

### 实验3：prefix_caching效果（20分钟）
```bash
# 启动时加 --enable-prefix-caching
# 发送两次：相同system prompt + 不同user message
# 比较第一次和第二次的TTFT
```

| 请求 | TTFT (ms) | 说明 |
|------|-----------|------|
| 第1次（无缓存）|  | KV Cache冷启动 |
| 第2次（命中缓存）|  | 跳过Prefill |

### 实验4：batch_size对吞吐的影响（20分钟）
```python
import requests, time, concurrent.futures

def send_req():
    r = requests.post('http://localhost:8000/v1/chat/completions',
        json={'model':'Qwen/Qwen2.5-7B-Instruct-AWQ',
              'messages':[{'role':'user','content':'写一首关于春天的五言绝句'}],
              'max_tokens':64})
    return r.elapsed.total_seconds()

# 分别测试并发数 1 / 4 / 16
for n in [1, 4, 16]:
    start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        times = list(ex.map(lambda _: send_req(), range(n)))
    total = time.time() - start
    print(f'并发{n}: 总时间{total:.1f}s, 吞吐{n/total:.1f} req/s')
```

| 并发数 | 总时间(s) | 吞吐(req/s) |
|--------|----------|------------|
| 1 | | |
| 4 | | |
| 16 | | |

---

## 第三小时：综合思考 + Week总结（60分钟）

### 综合思考题（30分钟，写下自己的答案）
这三道题跨越本周所有概念，没有标准答案，写出你的理解即可：

1. **如果你要优化一个对话服务的用户体验（用户感受到的速度）**，应该优先优化TTFT还是TPOT？为什么？

2. **你的5070Ti实测速度是理论上限的多少%？** 差距的原因你能解释几条？

3. **prefix_caching的第二次请求TTFT为什么能大幅降低？** 从KV Cache的角度解释。

---

### Week 1 总结（30分钟）
**完成下面的填空，这是本周学习质量的真实检验：**

```
本周核心知识地图：

1. 前向流程：
   token → [    ] → [    ] → ... → [    ] → 下一个token

2. 两阶段：
   Prefill：___bound，决定___，prompt越长越___
   Decode：___bound，决定___，主要受___限制

3. 显存公式：
   权重显存 = ___
   KV Cache = ___

4. 最重要的数字（默写）：
   A100带宽：___，5070Ti带宽：___
   7B FP16：___GB，7B INT4：___GB
   5070Ti跑7B INT4理论上限：___tok/s

5. Roofline：
   算术强度 = ___
   A100的Ridge Point = ___FLOP/Byte
   Decode在图上靠___（左/右），原因：___

本周最大收获：_______________

还没搞清楚的地方：_______________
```

---

## 下周预告
Week 2 进入KV Cache优化专题：PagedAttention如何解决显存碎片，FlashAttention如何减少HBM访问
