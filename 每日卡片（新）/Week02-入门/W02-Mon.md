# Week 2 · 周一（6.2）：CUDA编程模型

> 预计时间：60分钟｜类型：概念理解

## 今日目标
理解GPU并行执行的层次组织：Grid → Block → Warp → Thread，能说清楚各层的调度和通信特性。

---

## 快速回顾（5分钟）

**问题**：GPU的显存带宽是多少？Decode阶段为什么是memory-bound？
> 5070Ti显存带宽约896 GB/s。Decode阶段batch=1时，每生成一个token需要加载全部模型权重，但计算量极小（一次向量×矩阵），算术强度约1 FLOP/Byte，远低于GPU算力/带宽比，因此带宽是瓶颈。

---

## 精读材料（25分钟）

- NVIDIA CUDA Programming Guide Chapter 2: Programming Model
  https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#programming-model
- **只需读 "Programming Model" 这一章**，重点是 Thread Hierarchy 和 Memory Hierarchy 两节
- 重点关注：`<<<gridDim, blockDim>>>` 参数的含义，以及 Block 和 Warp 的关系

---

## 核心知识点（15分钟）

- **Grid / Block / Warp / Thread**：从粗到细的并行层次。一个Grid包含多个Block，一个Block包含多个Warp，一个Warp固定包含32个Thread
- **SM（Streaming Multiprocessor）**：GPU的基本调度单元，一个Block只在一个SM上运行；5070Ti有70个SM
- **Warp = 32线程**：实际执行的最小调度单位，同一Warp内所有线程执行相同指令（SIMT模型）
- **Shared Memory**：Block内所有线程共享的片上高速存储，是Block内线程间通信的唯一手段；Block间无法直接通信
- **Block大小应为32的倍数**：若不是，最后一个Warp会有空闲线程，浪费计算资源

---

## 小任务（10分钟）

**手算驻留Block数**：5070Ti每个SM最多可驻留2048个线程，如果kernel用 `blockDim=256`，每个SM最多同时驻留几个Block？70个SM总共能同时驻留多少Block？

> 参考答案：每SM最多驻留 2048 / 256 = 8 个Block；70个SM共可同时驻留 70 × 8 = 560 个Block。

---

## 自测（5分钟）

**问题1**：一个Warp有几个线程？它的执行模式叫什么？
> 32个线程。执行模式叫SIMT（Single Instruction, Multiple Threads），同一Warp中的32线程在同一时钟周期执行相同指令。

**问题2**：Block内线程如何通信？Block之间可以直接通信吗？
> Block内线程通过Shared Memory通信，并用 `__syncthreads()` 同步。Block之间无法直接通信，只能通过Global Memory（HBM）间接交换数据。

---

## 明日预告
明天学习GPU显存层次（HBM、L2 Cache、Shared Memory、Register），理解各层容量和带宽的巨大差异。
