# Week 10 · 周六（8.2）：投机解码——综合实操

> 预计时间：180分钟｜类型：综合实操

## 今日目标
- 深入理解EAGLE和EAGLE-2的技术原理
- 完成加速比公式的完整推导和表格
- 完成投机解码各方案的全面对比表
- 完成vLLM投机解码实验（如有GPU）

---

## 第一小时（60分钟）

### 任务1：EAGLE原理深入学习（30分钟）

阅读EAGLE论文摘要和核心章节：Li et al. 2024 "EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty"

**EAGLE的核心insight**：

Token级别的draft信息损失大：
```
Token级draft (Medusa/经典投机):
  输入: token x_t (离散, 选了"猫"就完全丢失了"狗"的信息)
  一旦采样错误，完全偏离，没有"接近"一说

Feature级draft (EAGLE):
  输入: hidden state h_t (连续, 同时编码了"猫"和"狗"的可能性)
  即使预测的h'_{t+1}有微小偏差，通过LM Head解码仍可能得到正确token
```

**EAGLE Draft网络结构**：
```
Target位置t的前向输出:
h_t (hidden state, d_model维) → 存储，供EAGLE使用

EAGLE自回归draft (K步):
Step 1: draft_net(concat(h_t, embed(x_t))) → h'_{t+1} → LM_Head(h'_{t+1}) → x'_{t+1}
Step 2: draft_net(concat(h'_{t+1}, embed(x'_{t+1}))) → h'_{t+2} → x'_{t+2}
...
Step K: → x'_{t+K}
```

**参数量估算**（以Llama-3-7B, d_model=4096为例）：
- EAGLE draft网络：1层Transformer block ≈ 12 × d_model² × 2B ≈ 12 × 4096² × 2B ≈ 400MB
- 相比完整7B模型14GB，仅占约3%
- 推理速度：单层Transformer远快于Target的32层（约快32倍）

**EAGLE的加速比（论文数据）**：

| 方法 | Vicuna-7B | Vicuna-13B |
|------|-----------|-----------|
| 经典投机(68M draft) | 1.8x | 2.0x |
| Medusa-1 | 2.2x | 2.3x |
| EAGLE | 2.8x | 3.0x |

### 任务2：EAGLE-2动态树对比分析（30分钟）

**EAGLE-1（固定树）vs EAGLE-2（动态树）**：

EAGLE-1固定树示例（budget=7节点）：
```
Level 0:  [A] confidence: 0.9 → 展开
Level 1: [B][C] B:0.8, C:0.3 → 都展开（不管confidence低）
Level 2: [D][E][F][G] → 都展开（包括低confidence的C的子节点F,G）

问题：低confidence的节点（C,F,G）浪费了budget
```

EAGLE-2动态树示例（同样budget=7节点）：
```
Level 0:  [A] confidence: 0.9 → 展开 (1节点)
Level 1: [B][C] B:0.8→展开, C:0.3→暂不展开 (2节点)
Level 2: [D][E] D:0.7→展开, E:0.4→展开 (2节点)
Level 3: [H][I][J] → D和E各展开子节点 (2节点用于H,I)
共7节点，但路径更深（A→B→D→H可能达4层）

优势：budget集中在高confidence路径，期望接受长度更高
```

**EAGLE-2加速比提升数据**：
| 模型 | EAGLE-1 | EAGLE-2 | 提升 |
|------|---------|---------|------|
| Vicuna-7B | 2.8x | 3.5x | +25% |
| Vicuna-13B | 3.0x | 3.8x | +27% |
| LLaMA2-70B（代码） | 2.5x | 3.4x | +36% |

**为什么代码生成提升更大**：代码中部分token非常确定（括号、关键字），部分很不确定（变量名）。动态树能把budget集中在确定路径上深挖，对不确定分支果断放弃。对话任务中各位置不确定性相对均匀，动态分配收益较小。

---

## 第二小时（60分钟）

### 任务3：投机解码各方案完整对比表（30分钟）

填写完整对比表：

| 方法 | Draft来源 | 是否无损 | 是否需重训 | 额外显存 | 适用场景 | 加速比范围 |
|------|----------|---------|----------|---------|---------|----------|
| 经典投机解码 | 独立小模型 | 是 | 否 | 完整小模型 | 有配套小模型时 | 1.5-3x |
| Medusa-1 | Target额外Head | 近似 | 需训Head | Head参数(~0.5-1GB) | 已有模型,可训练 | 1.8-2.5x |
| EAGLE | Feature级Draft网络 | 是 | 需训Draft网络 | ~400MB | 追求高加速比 | 2.5-3.5x |
| EAGLE-2 | 动态Feature Draft | 是 | 需训Draft网络 | ~400MB | 追求最高加速比 | 3.0-4.0x |
| MTP（DeepSeek-V3） | 预训练时的多Head | 是 | 预训练内置 | Head参数(极小) | 新训练模型 | 1.5-2.5x |
| Lookahead | N-gram + Jacobi | 是 | 否 | 无 | 翻译/摘要/代码 | 1.0-3x |

### 任务4：加速比公式完整计算（30分钟）

**任务**：对以下6种场景，分别计算理论加速比（假设draft cost = 0）和实际加速比（draft/target = r = 0.1）：

| α | K | 理论加速比E | 实际加速比(r=0.1) |
|---|---|------------|-----------------|
| 0.5 | 5 | ? | ? |
| 0.7 | 5 | ? | ? |
| 0.9 | 5 | ? | ? |
| 0.7 | 3 | ? | ? |
| 0.7 | 7 | ? | ? |
| 0.8 | 5 | ? | ? |

公式：E = (1-α^(K+1))/(1-α)，实际 = E/(1+K×r)

> 参考答案（E = (1-α^(K+1))/(1-α)，实际 = E/1.5 for K=5,r=0.1）：
> α=0.5,K=5：E≈1.97，实际≈1.31；α=0.7,K=5：E≈3.08，实际≈2.05；α=0.9,K=5：E≈4.69，实际≈3.13
> α=0.7,K=3：E=(1-0.7^4)/0.3=(1-0.24)/0.3=2.53，实际=2.53/1.3≈1.95
> α=0.7,K=7：E=(1-0.7^8)/0.3=(1-0.057)/0.3=3.14，实际=3.14/1.7≈1.85（注意K=7时r=0.1，分母=1.7，所以K=7不一定比K=5好）
> α=0.8,K=5：E=(1-0.8^6)/0.2=(1-0.262)/0.2=3.69，实际=3.69/1.5≈2.46

---

## 第三小时（60分钟）

### 任务5：vLLM投机解码实验（如有GPU）（45分钟）

**环境准备**：
```bash
pip install vllm>=0.4.0
```

**Baseline测试（无投机解码）**：
```bash
# 启动服务
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --max-model-len 4096 \
    --port 8000
```

```python
# 测试脚本
import time, requests

prompts = {
    "知识问答": "请详细解释什么是机器学习，包括它的主要类型和应用场景。",
    "代码生成": "写一个完整的Python快速排序实现，包括注释。",
    "翻译": "请将以下段落翻译成英文：人工智能正在快速改变我们的生活方式。",
    "创意写作": "请写一首关于秋天的现代诗，表达思念之情。",
}

for name, prompt in prompts.items():
    start = time.time()
    resp = requests.post("http://localhost:8000/v1/completions", json={
        "prompt": prompt,
        "max_tokens": 200,
        "temperature": 0
    })
    elapsed = time.time() - start
    tokens = resp.json()["usage"]["completion_tokens"]
    print(f"{name}: {tokens/elapsed:.1f} tokens/s")
```

**投机解码测试**：
```bash
# 启动带投机解码的服务
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --quantization awq \
    --speculative-model Qwen/Qwen2.5-0.5B-Instruct \
    --num-speculative-tokens 5 \
    --max-model-len 4096 \
    --port 8001
```

**记录结果**：

| 任务类型 | Baseline tokens/s | 投机解码 tokens/s | 加速比 | 推测接受率 |
|---------|-----------------|-----------------|------|---------|
| 知识问答 | | | | |
| 代码生成 | | | | |
| 翻译 | | | | |
| 创意写作 | | | | |

**如果没有GPU**：分析预期结果——代码和翻译任务中，Qwen2.5-0.5B和7B分布更接近，接受率高，加速比更大；创意写作中分布差异大，接受率低，加速比小。

### 任务6：投机解码选型决策树（15分钟）

画出完整的选型决策树（基于D75的内容，自己重新画一遍，不看笔记）：

```
Q1: batch size通常多大？
  → batch ≥ 16: 不建议投机解码（收益有限）
  → batch < 16: 继续

Q2: 是否在训练新模型？
  → 是: MTP（训练时内置，推理零开销）
  → 否: 继续

Q3: 是否有同系列小模型且显存充足？
  → 是: 经典投机解码（最简单，无需训练）
  → 否 / 追求极致: 继续

Q4: 是否可以做post-training？
  → 是: EAGLE-2（效果最好） > Medusa
  → 否: 继续

Q5: 任务特性？
  → 翻译/摘要/代码: Lookahead Decoding（零成本）
  → 通用/无GPU可用: 暂无好方案
```

---

## 完成检查
- [ ] EAGLE原理理解（feature级vs token级的差异，draft网络结构）
- [ ] EAGLE-2动态树对比（固定树的浪费 + 动态树的优化）
- [ ] 投机解码6方案完整对比表
- [ ] 加速比公式6种场景计算表（含理论和实际）
- [ ] vLLM投机解码实验（或预期分析）
- [ ] 选型决策树（自己重新画不看笔记）
