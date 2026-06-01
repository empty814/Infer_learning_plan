# Week 1 · 周六（5.31）：实操深化——画图 + 计算 + 部署准备

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第1小时画图固化概念 → 第2小时完成计算表格 → 第3小时部署准备

## 今日目标
把本周学的概念全部用图表输出，完成GPU对比表计算，为明天的部署实验做好环境准备

---

## 第一小时：画图固化（60分钟）

### 任务1：GPT-2前向流程图（20分钟）
画一张完整的前向传播流程图，要求：
- 路径：input_token → embedding → +pos_encoding → [Layer×N] → final_LN → linear → logits → sampling → output_token
- 在每个箭头旁标注tensor形状变化（以GPT-2 small为例）：
  - 输入：[seq_len]
  - Embedding后：[seq_len, 768]
  - MHA后：[seq_len, 768]
  - FFN后：[seq_len, 768]
  - 最终linear后：[seq_len, 50257]

### 任务2：推理两阶段时间线（15分钟）
画一条水平时间线：
```
[←── Prefill（并行处理512 tokens）──→][Decode t1][Decode t2]...[Decode tN]
        ↑                                    ↑
    决定TTFT                            决定TPOT
```
标注：Prefill是compute-bound，Decode是memory-bound

### 任务3：计算GPT-2 small参数量（25分钟）
自己手算总参数量（目标约124M）：
- Embedding层：50257 × 768 = 38,597,376 ≈ 38.6M
- 每层Transformer（×12）：attention + FFN + LN
  - Attention：4 × 768² = 2,359,296
  - FFN：2 × 768 × 3072 = 4,718,592（含偏置约+4K）
  - 每层合计约 7.1M
  - 12层合计：约 85M
- 最终LN：768×2 ≈ 1.5K
- 总计：38.6 + 85 ≈ **124M** ✓

---

## 第二小时：计算表格（60分钟）

### 任务4：完整GPU对比表（30分钟）
自己填写（不看答案，填完再对照）：

| GPU | 显存 | 带宽 | FP16算力 | Decode上限(7B FP16) | Decode上限(7B INT4) |
|-----|------|------|----------|---------------------|---------------------|
| A100 | | | | | |
| H100 | | | | | |
| 5070Ti | | | | | |

参考答案：
| GPU | 显存 | 带宽 | FP16算力 | 7B FP16 tok/s | 7B INT4 tok/s |
|-----|------|------|----------|----------------|----------------|
| A100 | 80GB | 2TB/s | 312T | 143 | 571 |
| H100 | 80GB | 3.35TB/s | 990T | 239 | 957 |
| 5070Ti | 16GB | 896GB/s | 180T | 64 | 256 |

### 任务5：显存场景表（30分钟）
LLaMA-2-7B FP16，填完整三个场景：

| 场景 | 权重 | KV Cache计算过程 | KV Cache | 总计 | 5070Ti 16GB能跑？ |
|------|------|------------------|----------|------|-------------------|
| batch=1, seq=2048 | 14GB | 2×32×4096×2048×1×2B | 1GB | 15GB | 勉强（需量化） |
| batch=8, seq=2048 | 14GB | | 8GB | 22GB | 不行 |
| batch=32, seq=2048 | 14GB | | 32GB | 46GB | 不行 |

---

## 第三小时：Roofline图 + 部署准备（60分钟）

### 任务6：手画Roofline图（30分钟）
以A100为例，在纸上画出（用对数坐标）：
- X轴：算术强度（FLOP/Byte），范围1～1000
- Y轴：性能（TFLOPS），范围1～1000
- 斜线段：斜率 = 2（TB/s），从左下角开始
- 水平段：y = 312 TFLOPS
- Ridge Point：x = 156
- 标注三个工作点：
  - Decode(batch=1)：x≈1，y≈2 TFLOPS
  - Decode(batch=32)：x≈32，y≈64 TFLOPS
  - Prefill(seq=512)：x≈300，y≈312 TFLOPS

### 任务7：部署环境准备（30分钟）
为明天的实验做准备：
```bash
# 检查GPU状态
nvidia-smi

# 安装vLLM（如果还没装）
pip install vllm

# 预下载模型（需要时间，先发起下载）
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-AWQ

# 备选：下载GGUF格式
# https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF
```
确认：模型文件已在本地，vLLM可以正常import

---

## 今日回顾（不计时）
完成后对照检查：
- [ ] 流程图画完，tensor形状标注正确
- [ ] GPU对比表填写，数字心算能算出来
- [ ] Roofline图画完，三个工作点位置正确
- [ ] 部署环境准备好，明天可以直接开始实验
