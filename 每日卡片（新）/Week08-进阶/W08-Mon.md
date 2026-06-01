# Week 8 · 周一（7.14）：标准Attention的IO瓶颈

> 预计时间：60分钟｜类型：概念理解

## 今日目标
能算出标准attention的HBM读写量，理解为什么attention是memory-bound而非compute-bound

---

## 快速回顾（5分钟）

**问题**：MLA为什么需要额外缓存d_rope维度的RoPE key，而不能直接从latent恢复？

> RoPE需要对K施加位置相关的旋转变换。如果对K做RoPE，就无法只缓存c_t了（因为旋转后的K无法从c重新生成出带正确位置信息的版本）。解决方案是把K分成两部分：一部分从latent生成（不加RoPE），另一部分单独缓存且加RoPE（d_rope维度很小如64维）。

---

## 精读材料（25分钟）

- FlashAttention论文（Dao et al., 2022）Section 1-2：https://arxiv.org/abs/2205.14135
- **只需读**：Section 1（Introduction），Section 2.1-2.2（标准attention的IO分析）
- 重点关注：S=QK^T这一步的内存占用是多少？为什么N×N矩阵是"瓶颈根源"？什么叫arithmetic intensity？

---

## 核心知识点（15分钟）

- **标准attention三步**：S=QK^T（写N×N到HBM）→ P=softmax(S)（读N×N，写N×N）→ O=PV（读N×N，写N×d），共约4N²次HBM访问
- **N×N矩阵的问题**：N=8192时，单head S矩阵 = 8192×8192×2B = 128MB，远超A100 SRAM（约20MB）
- **memory-bound的判断**：算术强度 = FLOPs/Bytes。Softmax操作强度≈1 FLOP/Byte；A100算力/带宽比≈156 FLOP/Byte，远大于1，因此受限于带宽
- **SRAM vs HBM**：SRAM（片上，约20MB，极快）；HBM（片外，~80GB，~2TB/s带宽但比SRAM慢10-100倍）
- **关键insight**：中间矩阵S和P必须写入HBM（SRAM放不下），每次读写都有高延迟，这是瓶颈

---

## 小任务（10分钟）

**手算N×N矩阵大小**：单个attention head，FP16，N分别为1024、4096、8192时，S矩阵（N×N）各占多少MB？

> 参考答案：N=1024：1024×1024×2B = 2MB；N=4096：4096×4096×2B = 32MB；N=8192：8192×8192×2B = 128MB。32个heads时再乘32：N=8192时 = 4GB（单个sample的attention矩阵）。

---

## 自测（5分钟）

**问题1**：标准attention为什么是IO-bound而不是compute-bound？

> 因为中间矩阵S(N×N)和P(N×N)必须在HBM中materialized，总HBM访问量为O(N²)，而计算量为O(N²d)。算术强度约为O(d)≈128，低于A100的计算/带宽拐点(~156)，因此受限于内存带宽而非计算能力。

**问题2**：如果能避免将N×N矩阵写入HBM，IO理论上能降到多少？

> 降到O(Nd)，即只需要读写Q、K、V、O这些N×d的矩阵。这正是FlashAttention的目标——通过分块在SRAM内完成计算，避免将N×N的中间矩阵materialized到HBM。

---

## 明日预告
明天学习FlashAttention的核心策略——Tiling，理解如何把Q/K/V分block在SRAM内完成计算。
