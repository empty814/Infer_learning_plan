# Week 11 · 周日（8.10）：进阶阶段终极总结

> 预计时间：180分钟

---

## 进阶阶段闭卷回顾（60分钟）

### 第一部分：量化和KV Cache（30分钟）

先不看笔记回答，写完后对照核查：

**Q1**：AWQ的核心思想是什么？为什么叫"Activation-Aware"？

> AWQ观察到模型中少量权重通道对输出影响特别大——对应activation绝对值大的通道。"Activation-Aware"是指通过观察激活值的分布来判断哪些权重通道重要。AWQ对重要通道使用更高的等效精度（per-channel scaling），而非所有通道统一量化。核心：不均匀对待权重，让重要通道的量化误差最小。

**Q2**：请默写KV Cache一层的大小公式，并算出Llama-3-8B（32层, 8 KV heads, head_dim=128）在seq_len=4096, batch=1时的总KV Cache大小。

> 公式：2 × num_layers × num_kv_heads × head_dim × seq_len × batch × bytes_per_dim。代入：2 × 32 × 8 × 128 × 4096 × 1 × 2B = 2,147,483,648 B = 2GB。

**Q3**：PagedAttention的核心机制一句话描述？它解决了什么问题？

> 核心机制：借鉴OS虚拟内存分页思想，将KV Cache划分为固定大小的block（如16 token），通过block table实现logical到physical的非连续映射，按需分配。解决了传统KV Cache预分配固定大小连续显存导致的严重碎片问题（利用率仅~50%），将利用率提升到>95%。

**Q4**：MLA存储的是什么？压缩了多少倍？为什么能保持质量？

> MLA存储每token的低维latent向量c_t（如512+64=576维，而非原始的32768维），压缩约57倍。能保持质量的原因：W_down和W_up是learned的，模型在训练时学会了用576维的latent保留足够信息来重建高质量的K/V，并且W_up_K对不同head有不同的投影行，保留了head间的多样性。

### 第二部分：Attention优化和投机解码（30分钟）

**Q5**：FlashAttention的核心insight是什么？Online Softmax为什么是其前提？

> FA通过tiling将Q/K/V分块在SRAM内完成attention计算，避免将N×N的中间矩阵写入HBM，IO从O(N²)降到O(N²d²/M)。Online Softmax是前提：分块时每块只看到部分K，不知道全局max和sum，必须用online方式维护running max(m)和running sum(l)，在新块到来时rescale之前的结果。没有Online Softmax就无法正确分块计算softmax。

**Q6**：投机解码的理论加速比公式是什么？α=0.8, K=5时实际加速比（draft/target=0.1）约多少？

> E = (1-α^(K+1))/(1-α)，实际 = E/(1+K×r)。α=0.8, K=5：E = (1-0.8^6)/0.2 = 3.69，实际 = 3.69/1.5 = 2.46x。

**Q7**：MTP和Medusa的本质区别是什么？已有训好的模型选哪个？

> 本质区别：MTP在预训练阶段与主模型联合优化，天然对齐（接受率0.8-0.9）；Medusa是事后添加，backbone的hidden state为单步预测优化，对齐度较低（接受率0.6-0.7）。已有模型：选Medusa（MTP需要从头预训练，不能事后添加）。如果追求最高加速比且可接受训练成本，EAGLE-2更优。

**Q8**：为什么batch≥16时投机解码收益趋零？

> 因为batch增大时算术强度提升（batch=N时强度≈N FLOP/Byte），Decode本身从memory-bound逐渐变为compute-bound。投机解码的加速来源是"把memory-bound的Decode合并为compute-bound的验证"，当Decode本身已经compute-bound时，合并步骤的优势消失。同时大batch下Draft开销N倍增大，可能变成净损失。

---

## 综合思考（30分钟）

**问题1**：回顾整个进阶阶段（量化、KV Cache、Attention优化、投机解码），这四大模块的优化各自针对LLM推理的哪个瓶颈？有没有哪个瓶颈被多个模块共同覆盖？

> 参考思路：量化针对"模型权重太大导致的显存不足和每次forward的数据搬运量大"；KV Cache优化针对"长序列推理时KV存储的显存压力"（分配/压缩/架构三个角度）；Attention优化针对"attention计算本身的IO瓶颈和硬件利用率"（FA系列针对prefill，Flash Decoding针对decode）；投机解码针对"自回归生成的串行性和memory-bound低效"。共同覆盖：显存压力同时被量化（减少模型大小）、KV Cache优化（减少KV存储）覆盖；decode效率同时被Flash Decoding（提升并行度）和投机解码（合并多步）覆盖。

**问题2**：如果要用一套统一的框架理解所有这些优化，核心认知是什么？

> 参考思路：所有优化的本质都是"提升算术强度（FLOPs/Bytes），减少无效等待时间"：量化减少每次加载的Bytes（提升强度）；KV Cache优化减少KV的存储和访问Bytes（提升强度）；FA通过tiling减少HBM读写Bytes（降低IO的绝对量）；投机解码将多次memory-bound的1-token操作合并为一次compute-bound的K-token操作（直接提升强度）。这个统一视角可以帮助快速判断新优化技术的有效性——它是否减少了Bytes访问或提升了有效FLOPs？

**问题3**：展望未来，你认为LLM推理加速的下一个重要突破会在哪个方向？为什么？

> 这是开放题，以下供参考：(1) 硬件专用化（NPU/TPU for inference）——专为inference设计的硬件，比通用GPU在算术强度和内存带宽上更优化；(2) 模型架构创新（如MLA的推广）——设计天然适合inference的架构（低KV Cache、可并行decode）；(3) 系统级统筹（prefill-decode分离、disaggregated serving）——将prefill和decode的计算分配到不同节点，各自优化；(4) 投机解码的进一步发展（更好的draft策略、自适应K）——接受率接近1时加速可达K+1倍。

---

## 进阶阶段总结（30分钟）

请完成以下进阶阶段全面总结框架：

### 知识结构总结

**四大模块及核心方法**：

1. **量化**：减少模型权重的bit数
   - AWQ（保护显著通道，activation-aware）
   - GPTQ（Hessian误差补偿，OBS框架）
   - FP8（E4M3精度优先，在线量化）
   - 关键数字：INT4→7B模型从14GB压缩到3.5GB

2. **KV Cache优化**：减少长序列推理的显存压力
   - PagedAttention（利用率50%→95%）
   - Prefix Caching（相同前缀TTFT降60-80%）
   - GQA/MLA（架构级4x/57x压缩）
   - FP8/INT4量化（2-4x压缩）
   - SnapKV（一次性selection，支持超长序列）

3. **Attention优化**：减少attention计算的IO瓶颈
   - FA v1（Tiling+Online Softmax，IO O(N²)→O(N²d²/M)）
   - FA v2（循环重排，利用率25%→73%）
   - FA v3（H100 Warp Specialization + FP8）
   - Flash Decoding（split-K，decode并行度×k_splits）
   - MLA（57x KV压缩，与FA正交）

4. **投机解码**：减少自回归串行的低效
   - 经典方案（独立小模型，1.5-3x）
   - Medusa（Target额外Head，1.8-2.5x）
   - EAGLE-2（动态Feature Draft，3.0-4.0x）
   - MTP（预训练内置，1.5-2.5x，零推理开销）
   - Lookahead（N-gram零成本，场景依赖）

### 认知变化记录

**进阶阶段前我认为**：（填写学习前的认知）

**进阶阶段后我理解到**：
（用2-3句话描述核心认知变化，例如："LLM推理的瓶颈不在计算能力，而在内存带宽——所有优化的本质都是减少数据搬运或提升算术强度。"）

### 遗留疑问（后续探索）

（记录3-5个仍未完全理解的问题，带到下一阶段）

---

> 恭喜完成进阶阶段全部35天的学习！
> 下一阶段将进入系统工程实践，学习如何将这些优化技术组合部署到生产环境中，包括vLLM源码解读、自定义kernel开发、Continuous Batching系统设计等。
