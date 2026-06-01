# Week 15 · 周三（9.3）：llama.cpp部分Offload实测 - -ngl参数

> 预计时间：60分钟｜类型：实验实测

## 快速回顾（5分钟）
**Q：CPU offload场景中，为什么量化（INT4）比FP16有更大的额外收益？**

> 量化将每层权重压缩4倍（fp16→4bit），传输量减少4倍；同样GPU显存能放更多层减少offload需求；CPU上计算量化模型也更快（内存带宽利用率更高）。三重好处使量化对offload场景收益特别大。

---

## 精读材料（20分钟）
- llama.cpp文档：https://github.com/ggerganov/llama.cpp
- **只读 `-ngl` 参数说明** 和常用命令示例
- 重点理解：ngl参数的含义、全部在GPU vs 部分offload的性能预期

---

## 核心知识点（15分钟）

- **-ngl参数**：指定放入GPU的Transformer层数（number of GPU layers），其余层在CPU上计算
- **全GPU时的瓶颈**：decode阶段受限于GPU HBM带宽（memory-bound），prefill受限于compute
- **部分offload时的瓶颈**：PCIe传输成为主要瓶颈，速度随CPU层数近似线性下降
- **GGUF量化格式**：Q4_K_M/Q5_K_M等，量化后模型更小，能放更多层到GPU
- **关键指标**：token/s（eval speed）和 prompt eval speed（prefill速度）

---

## 小任务（10分钟）
如果有GPU环境，运行以下命令并记录（建议用小模型如Qwen2-7B-GGUF）：

```bash
./llama-cli -m model.gguf -ngl 0  -p "Hello" -n 50  # 全CPU
./llama-cli -m model.gguf -ngl 14 -p "Hello" -n 50  # 50%GPU
./llama-cli -m model.gguf -ngl 28 -p "Hello" -n 50  # 全GPU
```

**如无GPU环境**，根据理论推算填写预期值并解释原因：

| -ngl值 | 预期token/s | 主要瓶颈 |
|--------|-----------|---------|
| 0（全CPU）| 约2-5 | CPU计算速度 |
| 14（50%GPU）| 约15-30 | PCIe传输 |
| 28（全GPU）| 约50-100 | HBM带宽 |

---

## 自测（5分钟）
**问题1**：为什么-ngl从最后几层增加到全GPU时速度提升特别明显？

> 最后几层通常包含lm_head（vocabulary projection），这是一个很大的矩阵乘(hidden×vocab_size)。这个操作在GPU上远快于CPU。此外全GPU避免了每个token都要做一次GPU→CPU→GPU的数据传输。

**问题2**：Q4_K_M量化对offload场景的额外好处是什么？

> 量化将每层权重压缩约4倍，意味着：(1)同样GPU显存能放更多层，减少offload需求；(2)需要offload的层传输量减少4倍，PCIe瓶颈缓解；(3)CPU上计算量化模型也更快（内存带宽利用率更高）。

---

## 明日预告
明天了解DeepSeek-V3的生产级MoE部署架构，学习实际大模型如何组合多种并行策略
