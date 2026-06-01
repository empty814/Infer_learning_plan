# Week 5 · 周四（6.26）：vLLM量化配置实测分析

> 预计时间：60分钟｜类型：实验分析

## 今日目标
理解vLLM中各种量化配置（AWQ + FP16 KV / AWQ + FP8 KV / FP8全量化）的配置方式，以及KV Cache量化为何能显著扩展支持的上下文长度。

---

## 快速回顾（5分钟）

**问题**：FP4 E2M1能表示哪些值？它为什么天然适配权重分布？
> 正值：{0, 0.5, 1, 1.5, 2, 3, 4, 6}（含负值共16个）。小值区域步长小（0.5）精度高，大值区域步长大（2）精度低。LLM权重服从正态分布，大部分值集中在小值区域，正好与FP4的精度分布吻合。

---

## 精读材料（20分钟）

- vLLM量化文档：https://docs.vllm.ai/en/latest/quantization/fp8.html
- vLLM KV Cache量化文档：https://docs.vllm.ai/en/latest/features/fp8_e5m2_kv_cache.html
- **只读各量化选项的启动命令和参数说明**，不需要读实现细节
- 重点关注：`--quantization`、`--kv-cache-dtype`、`--gpu-memory-utilization` 三个参数的组合效果

---

## 核心知识点（15分钟）

- **vLLM量化配置组合**：`--quantization` 控制模型权重量化（awq/gptq/fp8/bitsandbytes），`--kv-cache-dtype` 独立控制KV Cache精度（auto/fp8），两者可以独立组合
- **KV Cache大小公式**：每token KV Cache = 2 × n_layers × n_heads × head_dim × dtype_bytes；7B模型(32层×32头×128维)，FP16时每token=524KB，FP8时=262KB
- **FP8 KV Cache带来的上下文扩展**：同等显存下，FP8 KV让可支持的上下文长度翻倍（8K→16K），且精度损失<0.02 PPL
- **--gpu-memory-utilization**：控制预留给KV Cache的显存比例；总显存 × utilization - 模型显存 = KV Cache可用显存
- **FP8全量化模型**：精度损失极小（<0.05 PPL）但显存是AWQ的约1.7倍（7.5GB vs 4.5GB），适合有更多显存且追求精度的场景

---

## 小任务（10分钟）

**计算两种配置的最大上下文长度**：

配置B（AWQ INT4 + FP16 KV）：模型显存4.5GB，总显存16GB，gpu-memory-utilization=0.9，最多给KV Cache分配多少GB？对应最大上下文多少tokens？

配置C（AWQ INT4 + FP8 KV）：同样参数，最大上下文变为多少？

> 参考答案：
> - 配置B：KV Cache可用 = 16×0.9 - 4.5 = 14.4 - 4.5 = 9.9 GB
>   每token FP16 KV Cache = 2×32×32×128×2 Byte = 524,288 Byte ≈ 0.5MB
>   最大tokens = 9.9 × 1024 / 0.5 ≈ 20,275 tokens ≈ 20K tokens
> - 配置C（FP8 KV）：每token = 0.25MB
>   最大tokens = 9.9 × 1024 / 0.25 ≈ 40,550 tokens ≈ 40K tokens
>   （比配置B翻倍，可以支持更长的上下文）

---

## 自测（5分钟）

**问题1**：KV Cache使用FP8为什么对精度影响很小（<0.02 PPL）？
> KV Cache存储attention中K和V的中间结果。attention score经softmax后大部分值接近0或1，FP8 E4M3在这个范围精度足够；而且attention机制本身有软选择的容错性，轻微的数值变化对最终加权和影响很小。

**问题2**：什么场景下应该选FP8全量化而非AWQ INT4？
> 选FP8的场景：显存相对充裕（7B模型FP8需要7.5GB，AWQ只需4.5GB）但追求更高精度（FP8 PPL损失<0.05 vs INT4损失~0.15）；不想进行离线量化过程（FP8可以on-the-fly量化，即时加载即时使用）；Blackwell/Hopper硬件原生FP8 Tensor Core支持。

---

## 明日预告
明天整合两周量化知识，完成量化选型决策树，系统梳理各量化方案的适用边界。
