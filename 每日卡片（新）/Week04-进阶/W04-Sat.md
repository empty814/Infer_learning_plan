# Week 4 · 周六（6.21）：量化技术综合实操

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第1小时 手算+量化公式推导 → 第2小时 SmoothQuant代码模拟 → 第3小时 实际量化模型并测速

## 今日目标
完成手算INT4 per-channel量化流程，实现SmoothQuant等价变换的代码验证，实际量化一个模型并测量推理速度，记录量化前后的性能对比数据。

---

## 第一小时：手算量化完整流程（60分钟）

### 任务1：4×4矩阵 INT4 per-channel 量化（30分钟）

给定权重矩阵（模拟一个小的权重块）：
```
W = [[ 0.8,  -1.2,  0.3,  2.1],
     [-0.5,   3.7, -1.1,  0.6],
     [ 1.4,  -0.2,  0.9, -2.8],
     [ 0.1,   1.5, -0.4,  1.9]]
```

**步骤1：计算每行的 scale（对称INT4，range=[-7,7]）**
- row0: max(|x|) = 2.1, scale = 2.1/7 = 0.300
- row1: max(|x|) = 3.7, scale = 3.7/7 = 0.529
- row2: max(|x|) = 2.8, scale = 2.8/7 = 0.400
- row3: max(|x|) = 1.9, scale = 1.9/7 = 0.271

**步骤2：量化 q = round(x / scale)，clamp到[-7, 7]**

自行完成每行的计算，验证row0结果为 [3, -4, 1, 7]。

**步骤3：反量化 x_hat = q × scale**

验证row0结果：[3×0.3, -4×0.3, 1×0.3, 7×0.3] = [0.9, -1.2, 0.3, 2.1]

**步骤4：计算每行的MSE = mean((x_row - x_hat_row)^2)**

记录每行MSE，找出误差最大的行，分析原因。

### 任务2：对比 per-tensor vs per-channel 误差（30分钟）

对同一个矩阵W做per-tensor量化（用全局 max(|x|)=3.7 作为scale）：
- scale = 3.7/7 = 0.529
- 量化整个矩阵，反量化，计算全矩阵MSE

将per-tensor MSE与per-channel的每行平均MSE对比，计算精度提升比例。

---

## 第二小时：SmoothQuant 代码模拟（60分钟）

### 任务3：验证等价变换并对比量化效果（30分钟）

```python
import numpy as np

# 设置随机种子保证可复现
np.random.seed(42)

# 模拟激活矩阵（4 tokens, 8 hidden_dim）
# 其中第2和第5维有outlier
X = np.random.randn(4, 8) * 0.5
X[:, 2] = np.random.randn(4) * 50  # outlier channel
X[:, 5] = np.random.randn(4) * 80  # outlier channel

# 模拟权重矩阵（8 hidden_dim, 4 output_dim）
W = np.random.randn(8, 4) * 0.1

# 步骤1：计算per-tensor INT8量化的MSE
scale_pt = np.max(np.abs(X)) / 127
q_pt = np.round(X / scale_pt).clip(-128, 127)
x_hat_pt = q_pt * scale_pt
mse_pt = np.mean((X - x_hat_pt)**2)
print(f"Per-tensor INT8 MSE: {mse_pt:.6f}")

# 步骤2：应用 SmoothQuant（alpha=0.5）
alpha = 0.5
act_scales = np.max(np.abs(X), axis=0)       # (8,) 每个channel的最大激活
weight_scales = np.max(np.abs(W), axis=0)    # (8,) 每个channel的最大权重
s = (act_scales ** alpha) / (weight_scales ** (1 - alpha))

X_smooth = X / s
W_smooth = W * s[:, np.newaxis]  # 注意广播方向

# 验证等价性
Y_orig = X @ W
Y_smooth = X_smooth @ W_smooth
assert np.allclose(Y_orig, Y_smooth, atol=1e-6), "等价变换验证失败！"
print("等价变换验证通过")

# 步骤3：对X_smooth做per-tensor INT8量化
scale_smooth = np.max(np.abs(X_smooth)) / 127
q_smooth = np.round(X_smooth / scale_smooth).clip(-128, 127)
x_hat_smooth = q_smooth * scale_smooth
mse_smooth = np.mean((X_smooth - x_hat_smooth)**2)
print(f"SmoothQuant INT8 MSE: {mse_smooth:.6f}")
print(f"MSE改善比: {mse_pt / mse_smooth:.1f}x")
```

### 任务4：实验不同alpha值的影响（30分钟）

```python
# 测试 alpha = 0.3, 0.5, 0.7 对量化误差的影响
alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
results = []

for alpha in alphas:
    s = (act_scales ** alpha) / (weight_scales ** (1 - alpha))
    X_s = X / s
    # 量化X_s
    scale = np.max(np.abs(X_s)) / 127
    q = np.round(X_s / scale).clip(-128, 127)
    x_hat = q * scale
    mse = np.mean((X_s - x_hat)**2)
    results.append((alpha, mse))
    print(f"alpha={alpha:.1f}: MSE={mse:.6f}")

# 哪个alpha效果最好？是否接近0.5？
```

记录不同alpha的MSE，确认alpha=0.5附近效果最优。

---

## 第三小时：实际模型量化与测速（60分钟）

### 任务5：用 AutoGPTQ 量化一个小模型（30分钟）

```bash
pip install auto-gptq optimum
```

```python
from transformers import AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

model_path = "你的本地小模型路径"  # 推荐用Qwen2.5-1.5B减少等待时间

# 量化配置
quantize_config = BaseQuantizeConfig(
    bits=4,              # INT4
    group_size=128,      # group_size=128
    desc_act=True,       # act-order
    damp_percent=0.01,   # 数值稳定性参数
)

# 加载原始模型
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoGPTQForCausalLM.from_pretrained(model_path, quantize_config)

# 准备校准数据（128个样本）
calibration_texts = [
    "机器学习是人工智能的一个子领域...",
    "大语言模型通过海量文本训练...",
    # 可以用任意文本，128个样本
] * 64  # 重复以凑128条

calibration_data = [
    tokenizer(text, return_tensors="pt", max_length=512, truncation=True)
    for text in calibration_texts[:128]
]

# 执行量化（1.5B模型约2-3分钟）
model.quantize(calibration_data)

# 保存量化后模型
model.save_quantized("./qwen-1.5b-gptq-int4")
tokenizer.save_pretrained("./qwen-1.5b-gptq-int4")
print("量化完成！")
```

### 任务6：测量量化前后推理速度（30分钟）

```python
import time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from auto_gptq import AutoGPTQForCausalLM

# 测速函数
def measure_speed(model, tokenizer, prompt="请解释什么是量化", n=5):
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    # 预热
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=50)

    # 正式测速
    times = []
    for _ in range(n):
        start = time.time()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=100)
        elapsed = time.time() - start
        tokens = out.shape[1] - inputs["input_ids"].shape[1]
        times.append(tokens / elapsed)

    return sum(times) / len(times)

# 测试 FP16 原始模型
model_fp16 = AutoModelForCausalLM.from_pretrained(
    "你的本地小模型路径", torch_dtype=torch.float16, device_map="cuda"
)
tokenizer = AutoTokenizer.from_pretrained("你的本地小模型路径")
speed_fp16 = measure_speed(model_fp16, tokenizer)
print(f"FP16速度: {speed_fp16:.1f} tok/s")
del model_fp16
torch.cuda.empty_cache()

# 测试 INT4 GPTQ 量化模型
model_int4 = AutoGPTQForCausalLM.from_quantized(
    "./qwen-1.5b-gptq-int4", device_map="cuda"
)
speed_int4 = measure_speed(model_int4, tokenizer)
print(f"INT4 GPTQ速度: {speed_int4:.1f} tok/s")
print(f"加速比: {speed_int4 / speed_fp16:.2f}x")
```

记录结果：

| 指标 | FP16原始模型 | INT4 GPTQ |
|------|-------------|-----------|
| 模型大小(GB) | | |
| decode速度(tok/s) | | |
| 加速比 | | 1× 基准 |
| 理论加速比 | 1× | ~4× |
| 实测/理论比 | | |

分析：实测加速比与理论值（~4×）的差异原因？

---

## 完成检查

- [ ] 4×4矩阵 per-channel INT4 量化手算完成，记录每行MSE
- [ ] per-tensor vs per-channel MSE对比完成，计算精度提升比例
- [ ] SmoothQuant等价变换代码验证通过（assert无报错）
- [ ] 不同alpha（0.0, 0.3, 0.5, 0.7, 1.0）的MSE曲线记录完成
- [ ] 确认alpha=0.5附近效果最优
- [ ] AutoGPTQ量化完成，模型保存成功
- [ ] FP16 vs INT4 推理速度对比测试完成，记录加速比
- [ ] 分析实测加速比与理论值的差异原因
