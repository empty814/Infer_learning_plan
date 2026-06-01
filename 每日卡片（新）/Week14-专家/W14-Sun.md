# Week 14 · 周日（8.31）：综合思考 + Week 14 总结

> 预计时间：180分钟｜类型：深度思考 + 综合总结
> 建议节奏：第一小时通信-计算Overlap深度阅读 → 第二小时综合思考 → 第三小时Week总结

## 今日目标
补充学习通信-计算Overlap技术，完成分布式并行的综合思考，写出结构化总结

---

## 第一小时：通信-计算Overlap深度阅读（60分钟）

### 补充知识：D98内容（通信-计算Overlap）
阅读以下内容：
- vLLM源码中的async all-reduce实现（参考 `vllm/distributed/`）
- 或阅读关于NCCL通信与CUDA kernel并发的技术博客

**核心概念理解**：
- **Overlap核心思想**：让通信和计算在时间上重叠，用计算时间"掩盖"通信延迟
- **实现方式**：将大矩阵乘拆成多个小块，交错执行计算和通信
- **完全隐藏的条件**：计算时间 >= 通信时间
- **NVLink vs PCIe**：NVLink(600-900GB/s)远快于PCIe(64GB/s)，NVLink下更容易实现完全overlap

**估算一个例子**：
单层MLP计算（batch=32，hidden=4096，intermediate=14336，A100）：
- 计算量 = 2 × 4096 × 14336 × 32 FLOPs = ___
- 计算时间（312 TFLOPS）= ___ μs
- 通信量（batch×hidden×fp16）= 32 × 1 × 4096 × 2 = 256 KB
- NVLink(600GB/s)传输时间 = 256KB/600GB/s ≈ 0.4μs
- 结论：计算时间 >> 通信时间，**完全可以overlap**

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：给定场景：70B Dense模型，2个节点每节点8张H100(80GB)，如何部署？

请先自己写出方案，再对照参考：

> 参考：70B fp16 = 140GB，单卡放不下。方案：TP=8(每节点内，NVLink互联)，PP=2(两节点间，InfiniBand通信)。每个pipeline stage约35B = 70GB权重，TP=8后每卡约8.75GB权重，加上KV cache和激活绰绰有余。这是标准的TP+PP组合。

**思考题2**（20分钟）：TP、PP、EP三种并行策略的通信原语分别是什么？为什么不同？

> TP：all-reduce（每层forward的partial sum需要归约）；PP：点对点传输（只需传递stage间的激活，无需归约）；EP：all-to-all（每个token路由到不同expert所在的卡，每卡发给不同目的地的数据不同）。通信原语反映了并行维度的数学结构。

**思考题3**（20分钟）：如果TP=8时整体性能反而比TP=4慢，你会如何诊断原因？

> 参考排查方向：(1) 检查通信时间是否超过计算时间（用NCU或PyTorch profiler）——TP=8时计算量减半但通信量几乎不变；(2) 检查是否跨了节点（跨节点没有NVLink，InfiniBand比NVLink慢10-20倍）；(3) 检查occupancy——每卡计算量太小可能导致GPU利用率低；(4) 检查是否有kernel launch overhead占比增加。

---

## 第三小时：Week 14 总结（60分钟）

**完成下面的填空：**

```
Week 14 核心知识地图：

1. Tensor Parallelism（MLP层）：
   第一个Linear：___（按___切分）
   第二个Linear：___（按___切分）
   通信次数：每个MLP forward需要___次all-reduce
   通信量公式：___

2. TP的限制：
   实践中TP通常不超过___，原因：___
   TP增大时，计算量以___比例减少，通信量变化___

3. Pipeline Parallelism：
   Bubble ratio公式：___
   p=4, m=8时bubble ratio = ___
   1F1B调度的好处：激活显存从O(___) → O(___)

4. Sequence Parallelism：
   解决的问题：___
   关键思想：将all-reduce拆成___+___
   激活显存节省比例：___

5. Expert Parallelism：
   通信原语：___（原因：___）
   负载均衡的核心挑战：___
   capacity factor的作用：___

6. 关键数字（默写）：
   NVLink(H100)带宽：___
   InfiniBand NDR带宽：___
   PCIe 5.0带宽：___

本周最大收获：_______________

还没搞清楚的地方：_______________
```

---

## 下周预告
Week 15 进入实战：互联带宽实测、CPU Offload实验、DeepSeek-V3部署架构分析，以及分布式推理的综合闭卷回顾
