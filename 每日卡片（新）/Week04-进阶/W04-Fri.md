# Week 4 · 周五（6.20）：SmoothQuant vs GPTQ 场景选择

> 预计时间：60分钟｜类型：对比分析

## 今日目标
能根据部署场景（batch大小、显存限制、精度要求）选择合适的量化方案，理解W8A8与W4A16两种量化范式的本质差异。

---

## 快速回顾（5分钟）

**问题**：GPTQ的group-wise量化（group_size=128）相比per-column量化，精度和存储开销各有什么变化？
> 精度更高：LLaMA-7B INT4 per-column PPL=5.67 → group_size=128 PPL=5.51（接近FP16的5.47）。存储overhead约6.25%（每128个参数额外存一个FP16 scale+zero_point）。group_size=128是精度-开销的甜蜜点。

---

## 精读材料（20分钟）

- 回顾 SmoothQuant 论文的 Experiments 部分（Table 1-2，约2页）
- 回顾 GPTQ 论文的 Results 部分（Table 1-2，约2页）
- **只看实验结果表格和速度提升数据**，重点关注大/小batch下两者的性能差异
- 思考：两篇论文实验都在大batch高并发场景，但实际单卡推理多是小batch

---

## 核心知识点（15分钟）

- **W8A8（SmoothQuant）**：权重+激活都量化到INT8；压缩比2×；7B模型约7GB；大batch下INT8 GEMM计算优势显著（~1.56×加速）；适合高吞吐服务
- **W4A16（GPTQ）**：只量化权重到INT4，激活保持FP16；压缩比4×；7B模型约3.5GB；小batch下减少HBM搬运优势显著（~2-3×加速）；适合显存受限/单用户推理
- **大batch(≥32)时**：计算成为瓶颈 → SmoothQuant的INT8算力优势（Tensor Core INT8吞吐是FP16的2×）
- **小batch(1-4)时**：带宽成为瓶颈 → GPTQ减少4×权重搬运量直接提速
- **选型原则**：显存严重受限 → GPTQ；高并发大batch服务 → SmoothQuant；单用户对话 → GPTQ

---

## 小任务（10分钟）

**三个场景选型分析**：根据以下场景，选择量化方案并说明理由（每个场景只需2-3句话）：

1. RTX 5070Ti (16GB)，部署Qwen2.5-7B做个人助手（单用户对话，batch≈1）
2. A100 (80GB)，部署LLaMA-70B做高并发API服务（batch=64）
3. RTX 5070Ti (16GB)，要在同一张卡上同时跑7B模型和留大量KV Cache（长上下文）

> 参考答案：
> 1. GPTQ W4 group128：7B INT4仅3.5GB，剩余12.5GB给KV Cache；batch=1是memory-bound，4×权重减少直接提速；精度损失可忽略
> 2. SmoothQuant W8A8：70B INT8约70GB正好放下；batch=64计算密集，INT8 GEMM的算力优势（~1.56×）比减少搬运更重要
> 3. GPTQ W4：7B INT4仅3.5GB，留12.5GB给KV Cache；如果用SmoothQuant（7GB），长上下文KV Cache容易OOM

---

## 自测（5分钟）

**问题1**：为什么GPTQ在batch=1时加速明显，而SmoothQuant在大batch时更快？
> batch=1时是向量×矩阵，计算量小，瓶颈在从HBM搬运权重；GPTQ把W体积缩小4×，搬运时间直接减少4×。大batch时是矩阵×矩阵，计算量大成为瓶颈；SmoothQuant的INT8 GEMM算力是FP16的2×，这时算力优势发挥出来。

**问题2**：有没有结合两者的方案？
> 有，如W4A8：权重4bit减少存储，激活8bit减少计算精度需求。但实现需要专用的INT4×INT8 kernel，目前硬件支持有限。实践中更常见的是GPTQ W4 + FP8 KV Cache的组合，兼顾权重存储和KV Cache占用。

---

## 明日预告
明天（周六）集中完成本周所有重型实操：手算量化完整流程、运行SmoothQuant代码模拟、实际量化一个模型并测速。
