# Week 5 · 周六（6.28）：量化方案综合实操与Benchmark

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第1小时 AutoAWQ量化+部署 → 第2小时 多方案对比测试 → 第3小时 vLLM配置矩阵测试

## 今日目标
完成从原始FP16模型到AWQ INT4量化的完整流程，测试bitsandbytes NF4和GGUF Q4_K_M的实际性能，在vLLM中测试多种量化+KV Cache配置的吞吐和显存数据，建立基于真实数据的量化选型认知。

---

## 第一小时：AutoAWQ量化流程（60分钟）

### 任务1：安装依赖并量化模型（35分钟）

```bash
pip install autoawq vllm
```

```python
from awq import AutoAWQForCausalLM
from transformers import AutoTokenizer

# 使用1.5B或3B模型减少等待时间，也可以用7B（约5分钟）
model_path = "Qwen/Qwen2.5-7B-Instruct"  # 或本地路径
quant_path = "./qwen2.5-7b-awq-int4"

# 加载FP16模型
model = AutoAWQForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# 量化配置：INT4, group_size=128
quant_config = {
    "zero_point": True,    # 非对称量化（更精确）
    "q_group_size": 128,   # group_size=128
    "w_bit": 4,            # INT4
    "version": "GEMM"      # GEMM kernel（适合batch>1的serving）
}

# 执行量化（AutoAWQ内置使用pile/wikitext校准数据，约2-5分钟）
model.quantize(tokenizer, quant_config=quant_config)

# 保存
model.save_quantized(quant_path)
tokenizer.save_pretrained(quant_path)
print("AWQ量化完成！")
```

记录量化过程耗时（分钟）：___分钟

### 任务2：用vLLM加载量化模型（25分钟）

```bash
# 启动AWQ量化模型服务
python -m vllm.entrypoints.openai.api_server \
    --model ./qwen2.5-7b-awq-int4 \
    --quantization awq \
    --port 8000 \
    --gpu-memory-utilization 0.9

# 快速功能测试
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5-7b-awq-int4",
    "messages": [{"role": "user", "content": "1+1等于几？"}],
    "max_tokens": 20
  }'
```

观察vLLM启动日志，记录：
- 模型显存占用：___ GB
- 分配的KV Cache blocks数量：___
- 支持的最大序列长度：___

---

## 第二小时：多方案性能对比（60分钟）

### 任务3：bitsandbytes NF4测速（20分钟）

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch, time

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "你的本地模型路径",
    quantization_config=bnb_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained("你的本地模型路径")

# 测速（排除第一次warm-up）
input_ids = tokenizer("请解释深度学习中的注意力机制", return_tensors="pt").input_ids.to("cuda")
model.generate(input_ids, max_new_tokens=10)  # warm-up

start = time.time()
output = model.generate(input_ids, max_new_tokens=100)
elapsed = time.time() - start
print(f"bitsandbytes NF4: {100/elapsed:.1f} tok/s")
print(f"显存: {torch.cuda.max_memory_allocated()/1e9:.2f} GB")
```

### 任务4：GGUF Q4_K_M测速（20分钟）

```bash
# 如果已安装llama.cpp（或通过ollama测试）
# 方式1: llama.cpp bench
./llama-bench -m 你的模型.q4_k_m.gguf -n 100 -ngl 99

# 方式2: ollama（更简单）
ollama run qwen2.5:7b-instruct-q4_K_M
# 在另一个终端测速
time echo "请解释注意力机制" | ollama run qwen2.5:7b-instruct-q4_K_M
```

### 任务5：汇总三方案对比表（20分钟）

将以上测试结果填入对比表：

| 指标 | AWQ INT4 (vLLM) | NF4 (bitsandbytes) | GGUF Q4_K_M |
|------|----------------|-------------------|-------------|
| 模型显存(GB) | | | |
| 生成速度 batch=1 (tok/s) | | | |
| 量化耗时 | ~5分钟（离线） | 实时加载（慢） | 下载即用 |
| 安装难度 | 中（pip install） | 低（transformers） | 低（ollama）|
| 适合场景 | | | |

**写2-3句话总结**：三种方案最主要的差异点在哪里？你会在什么时候选哪种？

---

## 第三小时：vLLM量化配置矩阵（60分钟）

### 任务6：四种配置对比测试（60分钟）

**启动配置A（FP16基线，如显存够用）**：
```bash
python -m vllm.entrypoints.openai.api_server \
    --model 你的本地模型路径 \
    --port 8000 \
    --gpu-memory-utilization 0.95 \
    --max-model-len 4096
```

**启动配置B（AWQ INT4 + FP16 KV）**：
```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./qwen2.5-7b-awq-int4 \
    --quantization awq \
    --port 8001 \
    --gpu-memory-utilization 0.90
```

**启动配置C（AWQ INT4 + FP8 KV Cache）**：
```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./qwen2.5-7b-awq-int4 \
    --quantization awq \
    --kv-cache-dtype fp8 \
    --port 8002 \
    --gpu-memory-utilization 0.90
```

**测试脚本（顺序测试各配置）**：
```python
import requests, time, statistics

def test_config(port, model_name, n=8):
    prompt = "请解释大语言模型推理中memory-bound和compute-bound的区别，以及各自的优化策略。"
    speeds = []
    for _ in range(n):
        start = time.time()
        resp = requests.post(f"http://localhost:{port}/v1/chat/completions", json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 150
        })
        elapsed = time.time() - start
        tokens = resp.json()["usage"]["completion_tokens"]
        speeds.append(tokens / elapsed)
    return statistics.mean(speeds)

configs = {
    "A-FP16": 8000,
    "B-AWQ+FP16KV": 8001,
    "C-AWQ+FP8KV": 8002,
}

for name, port in configs.items():
    speed = test_config(port, "model")
    print(f"{name}: {speed:.1f} tok/s")
```

记录最终数据表：

| 配置 | 模型显存 | 最大支持Context | 实测tok/s | PPL变化 |
|------|---------|---------------|-----------|--------|
| A: FP16 | | | | 基线 |
| B: AWQ+FP16KV | | | | |
| C: AWQ+FP8KV | | | | |

---

## 完成检查

- [ ] AutoAWQ量化完成，记录耗时
- [ ] vLLM加载AWQ模型，记录显存和block数
- [ ] bitsandbytes NF4测速完成，记录速度和显存
- [ ] GGUF测速完成（via llama.cpp或ollama）
- [ ] 三方案对比表填写完整，写出选型总结
- [ ] vLLM三配置（FP16/AWQ+FP16KV/AWQ+FP8KV）测试完成
- [ ] 配置矩阵数据记录完整
- [ ] 写出FP8 KV Cache对上下文长度影响的具体数字
