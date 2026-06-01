# Week 15 · 周一（9.1）：互联带宽对比与拓扑感知调度

> 预计时间：60分钟｜类型：概念深化 + 数字记忆

## 快速回顾（5分钟）
**Q：Ring All-Reduce需要多少步完成？总通信量公式是什么？**

> N张卡共需要2×(N-1)步（N-1步reduce-scatter + N-1步all-gather）。总通信量 = 2 × (N-1)/N × data_size，与N近似无关（N大时趋近2×data_size）。

---

## 精读材料（25分钟）
- NVIDIA H100白皮书中的互联规格：https://www.nvidia.com/en-us/data-center/h100/
- InfiniBand NDR规格：https://www.mellanox.com/products/infiniband-drivers
- **重点阅读**：NVLink、NVSwitch、PCIe、InfiniBand四种互联的带宽和延迟数字，以及拓扑感知的调度原则

---

## 核心知识点（15分钟）

- **NVLink(H100)**：900GB/s双向(18条×50GB/s)，用于节点内GPU-GPU通信，延迟~μs
- **NVLink(A100)**：600GB/s双向，12条×50GB/s
- **PCIe 5.0**：64GB/s单向(x16)，用于GPU-CPU和无NVLink时的GPU-GPU（fallback）
- **InfiniBand NDR**：50GB/s单端口，用于跨节点通信，延迟~1-5μs
- **拓扑感知调度原则**：TP（高频高量通信）放NVLink连接的卡之间；PP（低频少量通信）放跨节点

---

## 小任务（10分钟）
在脑中构建一个典型集群的拓扑（文字描述即可）：

8节点×8卡H100集群：
- 节点内：8卡通过NVSwitch全互联（900GB/s）
- 节点间：InfiniBand NDR（50GB/s）
- 部署70B模型的并行策略：TP=___ 放节点内，PP=___ 放跨节点

> 参考：TP=8（利用NVLink高带宽做频繁all-reduce），PP=8（跨节点通信量小，InfiniBand足够）。

---

## 自测（5分钟）
**问题1**：NVSwitch比NVLink更优在哪？

> NVLink是点对点连接，NVSwitch是全互联交换机，所有GPU通过switch连接，任意两卡间能以全带宽通信且不互相干扰。NVSwitch实现non-blocking全互联，all-reduce可以一步完成而非ring的N-1步，大幅降低延迟。

**问题2**：为什么消费级GPU（如RTX系列）不适合多卡TP？

> 消费级GPU没有NVLink接口，只能用PCIe(64GB/s)做GPU间通信，比NVLink(600-900GB/s)慢10-14倍。TP需要频繁all-reduce（每层都要），PCIe带宽会成为严重瓶颈，多卡TP可能比单卡还慢。

---

## 明日预告
明天进行CPU Offload实测，通过实验理解GPU-CPU数据搬运的PCIe瓶颈
