# Week 16 · 周一（9.8）：Triton入门 - Vector Addition与编程模型

> 预计时间：60分钟｜类型：动手编程

## 快速回顾（5分钟）
**Q：分布式推理中，为什么TP通常不超过8（一个节点内GPU数）？**

> 两个原因：(1) TP需要频繁all-reduce，要求高带宽低延迟，只有节点内NVLink能满足；跨节点的InfiniBand带宽低延迟高，会严重拖慢TP；(2) 随TP增大，每卡计算量线性减少但通信量几乎不变，计算/通信比恶化，并行效率递减。

---

## 精读材料（25分钟）
- Triton官方Tutorial 1：https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
- **只读 Vector Addition Tutorial**，重点理解：program_id的含义、tl.arange/tl.load/tl.store/mask的用法
- 把Tutorial代码抄一遍并运行通过（如有环境）

---

## 核心知识点（15分钟）

- **program_id**：类似CUDA的blockIdx，标识当前program实例的编号
- **tl.arange(0, BLOCK_SIZE)**：生成连续索引向量，类似CUDA中threadIdx的作用
- **tl.load(pointer + offsets, mask=mask)**：从HBM加载数据到SRAM，mask处理越界地址
- **tl.store(pointer + offsets, value, mask=mask)**：将计算结果写回HBM
- **mask机制**：当数据长度不是BLOCK_SIZE整数倍时，防止越界访问（mask=False的位置不执行load/store）

---

## 小任务（10分钟）
解释Triton的编程粒度与CUDA的本质区别（文字，3-4句）：

> 参考答案：CUDA编程粒度是单个线程（thread），程序员需要手动管理线程协作、shared memory使用和同步。Triton的编程粒度是一个block（一组元素），编译器自动处理block内部的线程分配、shared memory使用和同步，大幅降低了开发复杂度。代价是放弃了对warp-level细节的控制，极致性能需要CUDA/CUTLASS手动实现。

---

## 自测（5分钟）
**问题1**：Triton中的program_id对应CUDA编程模型中的什么概念？

> program_id对应CUDA中的blockIdx，每个program实例相当于一个CUDA thread block，负责处理数据的一个分块。

**问题2**：为什么需要mask参数？如果不加mask会怎样？

> 当输入数据长度不是BLOCK_SIZE的整数倍时，最后一个block的部分线程会访问越界地址。不加mask会导致非法内存访问（segfault或读到垃圾数据）。mask=False的位置不会实际执行load/store。

---

## 明日预告
明天学习Triton的Fused Softmax，理解block-level并行和reduction操作，实现融合的softmax kernel
