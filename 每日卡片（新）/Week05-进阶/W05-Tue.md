# Week 5 · 周二（6.24）：多种量化方案对比：NF4、GGUF、FP8

> 预计时间：60分钟｜类型：横向对比

## 今日目标
理解bitsandbytes NF4、GGUF Q4_K_M、FP8三种量化方案的技术原理和工程定位，能根据场景选择合适方案。

---

## 快速回顾（5分钟）

**问题**：AWQ相比GPTQ最大的工程优势是什么？AutoAWQ的默认量化配置是什么？
> AWQ不需要计算Hessian矩阵，量化速度快（7B模型约2-3分钟 vs GPTQ的10分钟）、对校准数据不敏感、精度相当甚至略优。AutoAWQ默认：w_bit=4, group_size=128, zero_point=True（非对称量化）。

---

## 精读材料（20分钟）

- bitsandbytes NF4文档：https://huggingface.co/docs/bitsandbytes
- GGUF/llama.cpp关于Q4_K_M的介绍：https://github.com/ggerganov/llama.cpp（README中的量化说明）
- **只需快速浏览各自的技术说明**，重点理解定位差异，不需要读源码
- 重点关注：各方案的适用场景和硬件要求

---

## 核心知识点（15分钟）

- **NF4（bitsandbytes）**：基于正态分布设计的4bit数据类型，假设权重服从正态分布，将区间分为16个等概率区间；适合QLoRA训练（与PEFT集成），但推理kernel未深度优化，推理速度较慢（比AWQ慢3-4倍）
- **GGUF Q4_K_M**：K-quant系列，block_size=32（比AWQ的128更细），重要层（attention Q/K）用更高bit；适合llama.cpp/ollama跨平台部署，CPU+GPU混合推理，个人本地部署最方便
- **FP8 E4M3**：4bit指数+3bit尾数，非均匀表示天然适配神经网络分布；5070Ti (Blackwell) 硬件原生支持，无需dequant kernel；精度比INT8更好，PPL损失<0.05
- **推理速度排序（GPU）**：AWQ > GGUF(GPU offload) >> bitsandbytes NF4
- **选型核心**：追求GPU推理性能→AWQ；本地个人使用→GGUF+ollama；QLoRA微调→NF4；有Blackwell/Hopper硬件→优先FP8

---

## 小任务（10分钟）

**场景分析**：针对以下3种需求，快速给出推荐方案+1句理由：

1. 个人电脑（16GB显存），想一键部署7B模型对话
2. 生产服务器（A100 80GB），需要给多用户提供API服务（batch=32）
3. 研究团队要对7B模型做领域微调，显存只有16GB

> 参考答案：
> 1. GGUF + ollama：一键安装，不需要配置环境，社区模型丰富，个人使用速度足够（~70 tok/s）
> 2. SmoothQuant W8A8或FP8全量化：大batch计算密集，INT8/FP8算力优势比节省带宽更重要；A100显存充裕不需要INT4极限压缩
> 3. bitsandbytes NF4 + QLoRA：微调场景需要gradient计算，NF4与PEFT无缝集成；4bit量化将7B模型显存从14GB降到~5.5GB，16GB卡上可以训练

---

## 自测（5分钟）

**问题1**：bitsandbytes推理为什么比AWQ慢3-4倍？
> bitsandbytes的kernel为QLoRA训练设计（需支持backward），推理时每次forward都完整dequant整层权重再计算。AWQ有fused dequant+GEMM kernel（一边从INT4解压一边做乘法），不需要完整解压，kernel效率高出很多。

**问题2**：FP8 E4M3为什么比INT8更适合神经网络推理？
> FP8是非均匀间隔（指数分布），天然匹配神经网络权重/激活的分布（小值多大值少）——小值区域精度更高，大值区域精度稍低但这些值本来就少。INT8是均匀间隔，在小值区域精度不如FP8。另外FP8不需要额外的scale参数（自带指数），减少存储overhead。

---

## 明日预告
明天学习FP8/FP4格式的硬件实现：Blackwell架构如何原生支持FP4，以及这对推理的意义。
