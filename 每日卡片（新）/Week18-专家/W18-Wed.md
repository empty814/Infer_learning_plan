# Week 18 · 周三（9.24）：vLLM BlockManager精读 - KV Cache物理块生命周期

> 预计时间：60分钟｜类型：源码精读

## 快速回顾（5分钟）
**Q：slot_mapping是什么？Scheduler把它传给了谁？**

> slot_mapping是一个tensor，对每个要写入KV cache的token，记录它在全局KV cache tensor中的flat index（= physical_block_number × block_size + offset_in_block）。它从BlockManager的append_slots()生成，经由ModelRunner放入attn_metadata，最终传给Attention Backend的forward()，由reshape_and_cache kernel按位置写入KV cache。

---

## 精读材料（25分钟）
- vLLM源码：`vllm/core/block_manager_v2.py`（新版）或`vllm/core/block_manager_v1.py`
- 辅助：`vllm/core/block/`目录下的block allocator实现
- **重点阅读**：BlockManager的初始化（总block数计算）、`allocate()`、`can_append_slots()/append_slots()`、`free()`四个核心方法
- 理解：Physical Block与Logical Block的映射关系，以及CoW（Copy-on-Write）的触发场景

---

## 核心知识点（15分钟）

- **Physical Block**：GPU显存中固定大小的区域，存放block_size个token的Key和Value向量（每block = block_size × num_heads × head_dim × 2 × dtype_size字节）
- **Logical Block**：序列视角的block编号，第i个logical block通过block_table映射到某个physical block
- **allocate()**：新序列开始prefill时，计算`ceil(prompt_len / block_size)`个block，从free pool取出并建立logical→physical映射
- **can_append_slots() / append_slots()**：decode时检查/执行新token KV写入。当前block有空位则写入（slot = physical_block_id × block_size + offset），block已满则先从free pool分配新block
- **free()**：序列完成后遍历所有logical block，将physical block归还free pool（注意ref_count，CoW场景下多个seq共享block时只减引用不释放）
- **Copy-on-Write（CoW）**：beam search时多个beam共享前缀block，写入时才复制新block，节省显存

---

## 小任务（10分钟）
画出一个seq从allocate到3次append再到free的block状态变化（文字描述即可）：

> 参考：
> 1. allocate：prompt=20 token，block_size=16 → 分配2个physical block（p0存token 0-15，p1存token 16-19）；
> 2. append token21-token32：p1剩余slot写满后（token 20-31），分配p2存token 32；
> 3. free：seq完成，p0/p1/p2全部归还free pool，ref_count归零。

---

## 自测（5分钟）
**问题1**：vLLM为什么选择固定大小的block而不是动态连续分配？

> 固定block避免了内存碎片。连续分配时，不同长度的序列完成后释放的空间大小不一，会产生大量碎片导致实际可用显存远小于物理总量。固定block类似OS的分页机制，任何空闲block都可以分配给任何序列，利用率接近100%。代价是需要block_tables间接寻址，但PagedAttention kernel已高效处理这一开销。

**问题2**：如果一个序列decode到第17个token，block_size=16，会发生什么？

> 第17个token时，前16个token填满了第一个block（offset 0-15）。append_slots()检测到当前block已满（token_count % block_size == 0，进入新block的第1个slot），从free pool分配一个新的physical block，建立第二个logical block的映射。新token的slot = new_physical_block_id × 16 + 0。

---

## 明日预告
明天精读ModelRunner，理解prefill和decode在执行层面的区别，以及chunked prefill如何将两者混合在同一个batch中执行

