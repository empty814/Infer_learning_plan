# Week 7 · 周六（7.12）：KV Cache优化——综合实操

> 预计时间：180分钟｜类型：综合实操

## 今日目标
- 完成KV Cache三维度完整对比表格
- 完成KIVI量化的分场景计算表
- 完成MLA vs GQA vs MHA数值对比表
- 画出KV Cache优化的决策流程图

---

## 第一小时（60分钟）

### 任务1：KV Cache三维度汇总表（30分钟）

画出完整的方法对比表，每种方法均需填写：

| 维度 | 方法 | 核心思想 | 收益量级 | 代价/限制 | 是否需要训练 |
|------|------|---------|---------|----------|------------|
| 分配 | PagedAttention | 非连续block管理，类OS分页 | 利用率50%→95% | 需要kernel改写 | 否 |
| 分配 | Prefix Caching | 跨请求hash匹配复用prefix KV | TTFT降60-80% | 占用显存，有block对齐要求 | 否 |
| 压缩-量化 | FP8 KV Cache | FP16→FP8在线cast | 2x显存减半 | 需要H100/L40S等支持FP8的GPU | 否 |
| 压缩-量化 | KIVI INT4 | Key per-channel + Value per-token量化 | 4x压缩 | 轻微精度损失 | 否（tuning-free）|
| 压缩-eviction | SnapKV | prefill后一次性selection，只保留top-k KV | 固定显存上限 | 丢失未选中token信息 | 否 |
| 压缩-eviction | StreamingLLM | 保留sink tokens + 滑动窗口 | 支持无限长生成 | 无法recall窗口外信息 | 否 |
| 架构 | GQA | 多Q共享KV头 | G倍压缩 | 需训练时确定，不可后期添加 | 是 |
| 架构 | MLA | 低维latent存储，推理时恢复 | 50-60x压缩 | 需从头训练，推理多两次投影 | 是 |

填写完成后，思考：这些方法中哪些可以同时使用？是否有互斥的？

> 参考答案：所有方法基本正交，可以叠加。最强组合：GQA/MLA（架构层面）+ PagedAttention（分配层面）+ FP8量化（压缩层面）+ Prefix Caching（对重复prefix场景）。

### 任务2：KIVI量化分场景计算（30分钟）

以LLaMA-3-8B（32层，8 KV heads，head_dim=128）为基准，填写以下表格：

| dtype | 每token per layer (Bytes) | seq=4K batch=1 总KV Cache | seq=32K batch=1 总KV Cache | 相对FP16压缩比 |
|-------|--------------------------|--------------------------|--------------------------|--------------|
| FP16 (2B) | 2×8×128×2 = 4096 B = 4KB | 4KB×32×4096 ≈ 512MB | 4KB×32×32768 = 4GB | 1x |
| INT8 (1B) | 2KB | 256MB | 2GB | 2x |
| INT4 (0.5B) | 1KB | 128MB | 1GB | 4x |
| INT2 (0.25B) | 512B | 64MB | 512MB | 8x |

再算：在80GB显存的A100上，模型参数占16GB（FP16），各dtype下剩余64GB显存能支持的最大 seq×batch 乘积是多少？

> 参考答案：FP16：64GB/4KB/32 = 524,288（如batch=64, seq=8192）；INT4：可支持4倍，约 batch=256, seq=8192 或 batch=64, seq=32768。

---

## 第二小时（60分钟）

### 任务3：MLA vs GQA vs MHA完整数值对比（40分钟）

以DeepSeek-V2规格为参考（64层，128 Q heads，d_head=128，FP16），填写：

**每token每层KV Cache大小：**
- MHA（128 KV heads）：2 × 128 × 128 × 2B = 65,536 B = 64KB
- GQA（8 KV heads）：2 × 8 × 128 × 2B = 4,096 B = 4KB
- MLA（d_latent=512, d_rope=64）：(512 + 64) × 2B = 1,152 B ≈ 1.125KB

**不同seq_len下总KV Cache（64层，batch=1）：**

| seq_len | MHA总计 | GQA总计 | MLA总计 | MLA vs MHA |
|---------|---------|---------|---------|-----------|
| 1K | 64KB×64×1024 = 4GB | 4KB×64×1024 = 256MB | 1.125KB×64×1024 ≈ 72MB | 57x压缩 |
| 8K | 32GB | 2GB | 576MB | 57x压缩 |
| 32K | 128GB | 8GB | 2.3GB | 57x压缩 |
| 128K | 512GB | 32GB | 9GB | 57x压缩 |

**batch size影响**：设GPU有80GB，模型参数占40GB，剩余40GB给KV Cache，seq=8K时各方案最大batch：
- MHA：40GB / 32GB ≈ 1（刚好1个请求）
- GQA：40GB / 2GB = 20（可服务20个并发请求）
- MLA：40GB / 0.576GB ≈ 69（可服务69个并发请求）

### 任务4：KV Cache优化决策流程图（20分钟）

用以下结构画出决策流程（ASCII或手绘）：

```
部署新的LLM推理服务
        |
是否是新模型训练？
   是 → 考虑GQA/MLA架构（从根本上减少KV Cache）
   否 → 继续
        |
是否有大量重复prefix（如共享system prompt）？
   是 → 开启Prefix Caching（立竿见影）
   否 → 继续
        |
显存是否紧张（单卡跑不下或batch受限）？
   是 → 优先考虑FP8/INT4量化
   否 → 继续
        |
是否需要超长序列（>模型max_len）？
   是 → 考虑StreamingLLM或SnapKV
   否 → 基础配置（PagedAttention默认开启）已足够
```

---

## 第三小时（60分钟）

### 任务5：综合场景分析（60分钟）

**场景A（20分钟）**：在单张A100(80GB)上部署LLaMA-3-8B服务，要求支持32K上下文、batch=16，请评估原始配置是否可行，并给出优化方案。

计算过程：
- 模型参数：8B × 2B/param = 16GB
- 原始FP16 KV Cache：2×32×8×128×32768×16×2B = 64GB
- 总计：16+64 = 80GB（满载，无余量，不可行）

优化方案：
- 加FP8 KV Cache：64GB×0.5 = 32GB，总计48GB（可行）
- 或加KIVI INT4：64GB×0.25 = 16GB，总计32GB（更宽松）
- 注：LLaMA-3-8B已有GQA（8 KV heads），相比MHA已省4倍

**场景B（20分钟）**：一个客服机器人，所有对话共享一个3000 token的公司知识system prompt，用户消息平均150 token，每天10万次对话。分析每种KV Cache优化的必要性和优先级。

> 参考分析：最高优先级是开启Prefix Caching——3000/3150 ≈ 95%的prefill可跳过，每天节省10万次×95%的prefill计算，效果立竿见影。其次考虑FP8 KV Cache（如硬件支持）。Token eviction类方法不适合（会影响system prompt信息的利用）。

**场景C（20分钟）**：对比StreamingLLM和SnapKV在以下场景下的优劣：(1) 多轮长对话，每轮后需要recall早期内容；(2) 单次超长文档分析（只需总结结论，不需要recall原文）。

> 参考分析：场景1中StreamingLLM和SnapKV都有问题——两者都会丢弃部分历史信息，无法保证早期内容的完整recall。场景2中两者都适用：SnapKV可以通过attention-based selection保留最相关片段，StreamingLLM保留开头和结尾区域，都能支持超长序列的摘要任务。SnapKV在场景2中通常更好，因为selection更有针对性。

---

## 完成检查
- [ ] KV Cache三维度汇总表（8种方法全部填写）
- [ ] KIVI多dtype计算表（4种dtype，2个seq场景）
- [ ] MHA/GQA/MLA数值对比表（4个seq_len场景）
- [ ] batch size影响计算（3种方案的最大batch）
- [ ] KV Cache决策流程图
- [ ] 场景A分析（LLaMA-3-8B 32K 16batch可行性）
- [ ] 场景B分析（客服机器人优化优先级）
- [ ] 场景C分析（StreamingLLM vs SnapKV适用性）
