# Week 2 · 周五（6.6）：GPU性能指标与Roofline Model

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解occupancy、memory throughput、compute throughput的含义，能用Roofline Model判断一个kernel是计算瓶颈还是访存瓶颈。

---

## 快速回顾（5分钟）

**问题**：7B INT4模型理论decode速度是多少？实测为什么总是低于理论？
> 7B INT4模型大小约3.5GB，理论token/s = 896 / 3.5 ≈ 256 tok/s。实测低于理论的原因主要有：KV Cache也需读写占用带宽、框架调度开销、量化解码计算、实际带宽无法始终达到峰值。

---

## 精读材料（20分钟）

- 搜索阅读 "Roofline Model GPU" 相关博客，推荐 NVIDIA 技术博客
- NVIDIA Nsight Compute Profiling Guide 中 Metrics 部分（简读）：
  https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html
- **只需理解 occupancy、memory throughput、compute throughput 三个指标的定义和意义**
- 重点关注：如何用这两个throughput判断kernel瓶颈类型

---

## 核心知识点（15分钟）

- **Occupancy**：每SM活跃Warp数 / 每SM最大Warp数，反映SM资源占用率；不是越高越好，但过低（<25%）通常无法有效隐藏延迟
- **Memory Throughput**：实际显存带宽利用率；接近峰值(>80%) → memory-bound，优化方向是减少访存
- **Compute Throughput**：实际算力利用率；接近峰值 → compute-bound，优化方向是减少计算或降精度
- **Roofline Model**：以算术强度（FLOPs/Byte）为x轴，性能（TFLOPS）为y轴；斜线段=memory-bound，水平段=compute-bound；拐点 = 峰值算力 ÷ 峰值带宽
- **LLM推理kernel大多是memory-bound**：尤其是decode阶段

---

## 小任务（10分钟）

**计算5070Ti的Roofline拐点**：假设FP16 Tensor Core算力为200 TFLOPS，显存带宽为896 GB/s，拐点算术强度 = ?

另外，如果一个kernel每线程用64个register，每SM有65536个register，则每SM最多同时运行多少线程？occupancy = ?（假设每SM最大线程数2048）

> 参考答案：
> 拐点 = 200 × 10^12 / (896 × 10^9) ≈ 223 FLOPs/Byte。算术强度低于223的kernel是memory-bound，高于223的是compute-bound。
>
> register限制：65536 / 64 = 1024线程；occupancy = 1024 / 2048 = 50%。

---

## 自测（5分钟）

**问题1**：occupancy 50% 一定说明性能差吗？
> 不一定。Occupancy是资源占用指标而非性能指标。50% occupancy下如果Memory/Compute Throughput已接近硬件峰值，说明性能已经很好。有时降低occupancy反而允许每线程用更多register，提升单线程效率。

**问题2**：如何判断一个kernel是compute-bound还是memory-bound？
> 看两个throughput：若Memory Throughput接近峰值带宽（>80%）且Compute Throughput远低于峰值，则memory-bound；反之则compute-bound。也可计算实际算术强度，对照Roofline Model判断落在斜线段还是水平段。

---

## 明日预告
明天（周六）集中完成本周所有动手实操：层次结构图、显存金字塔图、Tensor Core算力表、理论性能计算表，以及Nsight Systems profiling实操。
