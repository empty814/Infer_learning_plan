# Week 11 · 周三（8.6）：投机解码实测——不同K值与任务类型

> 预计时间：60分钟｜类型：实操+分析

## 今日目标
在本地GPU上完成投机解码的完整实测（或理论分析），记录不同K值和任务类型下的实际加速效果

---

## 快速回顾（5分钟）

**问题**：Lookahead Decoding在翻译场景比创意写作快得多，根本原因是什么？N-gram命中率的高低由什么决定？

> 翻译场景中输出必然重用输入的词汇（专有名词、数字、句式），生成的文本与输入高度重叠，N-gram匹配频繁命中。创意写作中模型生成全新内容，与之前文本几乎没有N-gram重叠，cache几乎不命中。命中率的高低由"输出内容与已有文本（输入+历史输出）的词汇重叠程度"决定。

---

## 精读材料（15分钟）

- 回顾本周配置指南（vLLM投机解码参数）
- **只需读**：vLLM文档中speculative decoding的参数说明（`--speculative-model`, `--num-speculative-tokens`）
- 重点关注：如何从vLLM的输出日志中读取acceptance rate？不同K值下如何判断最优K？

---

## 核心知识点（15分钟）

- **实测关键指标**：tokens/s（整体吞吐）、TTFT（首token延迟）、acceptance rate（接受率）
- **投机解码会增加TTFT**：需要先加载draft模型，首请求比baseline慢（cache为空）
- **K值优化策略**：先从K=5开始，观察acceptance rate；如果α < 0.5考虑减小K；如果α > 0.8可以尝试K=7
- **任务类型影响**：代码/翻译 → 接受率高 → 加速比大；创意写作 → 接受率低 → 加速比小
- **Draft/Target配对建议**：同系列模型（如Qwen2.5-7B + Qwen2.5-0.5B），vocab完全一致，接受率更高

---

## 小任务（10分钟）

**如果有GPU**：按以下步骤启动服务并记录结果：

```bash
# Baseline
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq \
    --max-model-len 4096 --port 8000

# K=3
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ --quantization awq \
    --speculative-model Qwen/Qwen2.5-0.5B-Instruct \
    --num-speculative-tokens 3 --max-model-len 4096 --port 8001
```

记录（用代码生成任务，max_tokens=200）：Baseline tokens/s = ____，K=3 tokens/s = ____，加速比 = ____

**如果没有GPU**：根据理论分析填写预期值（Qwen2.5-0.5B和7B同系列，预期α≈0.7-0.8；K=5时预期加速比≈2-2.5x；代码任务预期加速比>对话任务）。

---

## 自测（5分钟）

**问题1**：实测发现K=7的加速比低于K=5，可能的原因是什么？

> 可能原因：(1) 接受率α不够高（如α=0.6时α^7极小），第6、7个位置几乎不可能被接受，白白增加了draft串行生成时间；(2) K=7时draft需自回归生成7步，累计延迟超过多接受那0.几个token的收益；(3) K增大导致每步KV Cache增长更多，可能影响内存效率。最优K通常在3-7之间，取决于具体α值。

**问题2**：为什么使用AWQ INT4量化的Target模型配合FP16的Draft模型，而不是两者都量化？

> Target模型7B FP16需要14GB显存，超出消费级GPU（如5070Ti 16GB）的可用空间（还需留给KV Cache和Draft）。AWQ INT4量化后约4GB，给Draft（1GB）和KV Cache（若干GB）留够空间。Draft模型只有0.5B参数，FP16仅1GB，不值得量化（量化反而可能降低draft质量影响接受率）。

---

## 明日预告
明天分析batch size对投机解码效果的影响，从算术强度的角度理解为什么大batch时收益递减。
