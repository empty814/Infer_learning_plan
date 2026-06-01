# Week 15 · 周二（9.2）：CPU Offload实测 - PCIe带宽瓶颈

> 预计时间：60分钟｜类型：实验理解

## 快速回顾（5分钟）
**Q：TP为什么不能无限增大？列出至少3个原因。**

> (1) TP需要高带宽低延迟互联（NVLink），超出节点后只有InfiniBand，带宽差10-20倍；(2) 随TP增大，每卡计算量以1/p减少但通信量几乎不变，通信/计算比恶化；(3) 每卡计算量太小时GPU利用率低（kernel launch overhead占比大）；(4) all-reduce延迟随参与卡数增加。

---

## 精读材料（20分钟）
- HuggingFace Accelerate文档：https://huggingface.co/docs/accelerate/usage_guides/big_modeling
- **只读 Big Model Inference的offload部分**，重点理解device_map参数、PCIe传输开销的理论计算

---

## 核心知识点（15分钟）

- **CPU Offload**：将部分模型层（权重）放在CPU内存，推理时按需搬到GPU计算
- **PCIe 4.0/5.0带宽上限**：32/64 GB/s，实际有效带宽通常为理论值70-80%（约25 GB/s）
- **Offload的核心开销**：每层需要传输weight_size的数据，decode时每token都要搬一次
- **Offload对prefill vs decode的影响差异**：Prefill大batch GEMM可分摊搬运开销；Decode每token搬一次，搬运开销占主导
- **量化对offload的好处**：INT4将每层权重压缩4倍，传输量减少4倍，PCIe瓶颈缓解

---

## 小任务（10分钟）
理论计算验证：

14B模型(fp16)每层参数量约 ≈ 2 × hidden² × 4 × 2B = 2 × 5120² × 4 × 2 ≈ 400MB

PCIe 4.0有效带宽~25GB/s：搬一层 = 400MB / 25GB/s = ___ ms

如果50%层offload（40层中20层在CPU）：每token额外延迟 = 20 × ___ ms = ___ ms

对应的decode速度上限 ≈ 1 / (额外延迟(s)) ≈ ___ tokens/s

> 参考：搬一层=16ms，20层=320ms，约3 tokens/s——非常慢，说明大比例offload基本不可用。

---

## 自测（5分钟）
**问题1**：Offload对prefill的影响比decode小，原因是什么？

> Prefill处理整个prompt的所有token，每层只需搬运一次权重就能计算所有token（大batch GEMM），计算时间长可以分摊搬运开销。而decode每次只生成一个token，每层搬运一次权重只做一次小GEMM，计算时间极短无法分摊，搬运开销占主导。

**问题2**：如果有两张GPU但单卡放不下完整模型，用TP还是offload更好？

> 通常用TP更好。TP利用两卡的NVLink/PCIe互联（即使PCIe也有64GB/s），远快于CPU offload场景。而且TP让两卡同时计算，吞吐翻倍。Offload虽然简单但速度惩罚大，只有在两卡连接带宽极低或框架不支持TP时才考虑。

---

## 明日预告
明天用llama.cpp的-ngl参数实测不同offload比例对推理速度的影响
