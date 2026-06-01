# Week 16 · 周二（9.9）：Triton - Fused Softmax

> 预计时间：60分钟｜类型：动手编程

## 快速回顾（5分钟）
**Q：Triton中的BLOCK_SIZE参数为什么要是2的幂次，且需要大于等于数据长度（对于softmax等reduction操作）？**

> BLOCK_SIZE需要是2的幂次是GPU硬件效率要求（内存对齐、向量化）。对于softmax这类需要整行归约的操作，BLOCK_SIZE必须 >= 行长度，因为需要整行数据在一个program内完成max和sum的reduction，如果小于行长度就无法一次性加载完整行。

---

## 精读材料（25分钟）
- Triton官方Tutorial 2：https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
- **只读 Fused Softmax Tutorial**，重点关注：每个program处理一行的设计、tl.max/tl.sum reduction操作、fused的含义（只需一次HBM读+写）

---

## 核心知识点（15分钟）

- **每个program处理一行**：grid = (n_rows,)，一个program_id对应一行
- **Reduction操作**：`tl.max(row, axis=0)` 在block内做归约求最大值
- **Fused的含义**：max、subtract、exp、sum、divide全部在SRAM中完成，只需一次HBM读+一次HBM写
- **BLOCK_SIZE约束**：必须 >= row_length，因为整行要fit在一个block里
- **数值稳定性**：先减max再exp，防止exp(large_number)上溢为inf

---

## 小任务（10分钟）
解释：为什么fused softmax比naive实现（多次HBM读写）快？量化分析一下内存访问次数的差异。

**Naive softmax的内存访问**（对一个矩阵的每一行）：
- 读一次：算max（1次HBM读）
- 读一次：算exp（1次HBM读）
- 读一次：算sum（1次HBM读）
- 读一次：做归一化（1次HBM读）
- 写一次：存结果（1次HBM写）
- **总计：4次HBM读 + 1次HBM写**

**Fused softmax**：
- **1次HBM读 + 1次HBM写**，节省75%的内存带宽

---

## 自测（5分钟）
**问题1**：减去max值的操作（`x - max(x)`）是为了什么？不减会有什么问题？

> 为了数值稳定性。如果x值很大（如1000），直接exp(1000)会导致浮点数上溢为inf，后续除法变成inf/inf=NaN。减去max后，最大的exp值为exp(0)=1，保证不会溢出。

**问题2**：如果行长度是2048，BLOCK_SIZE设为1024会怎样？如何处理？

> BLOCK_SIZE<行长度时，一个program无法一次加载完整行数据，无法在单个block内完成reduction（需要知道整行的max和sum才能计算softmax）。处理方式：需要外层循环分多次加载数据，维护全局max和sum的增量更新（类似Online Softmax算法）。

---

## 明日预告
明天自己动手写一个Fused RMSNorm kernel，进一步练习行级并行和reduction
