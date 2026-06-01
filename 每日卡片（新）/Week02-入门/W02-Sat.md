# Week 2 · 周六（6.7）：GPU硬件知识综合实操

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第1小时 绘图+层次结构 → 第2小时 性能计算表格 → 第3小时 Nsight Systems profiling实操

## 今日目标
完成本周所有重型动手任务：画出GPU层次结构图和显存金字塔图，制作Tensor Core算力对比表，填写完整的理论性能计算表，并完成一次Nsight Systems profiling实操，在timeline中识别prefill和decode阶段。

---

## 第一小时：图表绘制（60分钟）

### 任务1：CUDA线程层次结构图（25分钟）

用纸或绘图工具（draw.io / Excalidraw）画出完整的层次结构图：

**图的内容要求**：
- 最外层：Grid（一个kernel对应一个Grid）
- 第二层：Block（Grid包含多个Block，每个Block在一个SM上执行）
- 第三层：Warp（每Block包含多个Warp，一个Warp = 32线程）
- 最内层：Thread（每Warp 32个线程，SIMT执行）
- 在每层旁标注通信特性：Block间独立（无共享存储） / Block内共享Shared Memory / Warp内同步执行

**参考数字标注**：5070Ti有70个SM，每SM最多2048线程，blockDim=256时每SM最多8个Block，全GPU可同时驻留560个Block。

### 任务2：GPU显存层次金字塔图（35分钟）

画一个从底到顶的金字塔图，每层标注以下信息：

| 层次 | 容量 | 带宽 | 作用域 | 程序员可控？ |
|------|------|------|--------|-------------|
| HBM/GDDR（全局显存） | 16GB | ~896 GB/s | 全局 | 否（API访问） |
| L2 Cache | ~48MB | 数TB/s | 全部SM共享 | 否 |
| Shared Memory / L1 | 每SM ~128KB | ~19 TB/s | 单个SM | 是 |
| Register File | 每SM ~256KB | 极高（零延迟） | 单个线程 | 是（编译器） |

在图旁标注：Shared Memory / HBM 带宽比 = 19000 / 896 ≈ **21倍**。

---

## 第二小时：性能计算表格（60分钟）

### 任务3：Tensor Core算力对比表（20分钟）

查阅5070Ti官方规格页面（https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-ti/），记录并填写：

| 精度 | 算力（TFLOPS/TOPS） | 相对FP16倍数 |
|------|---------------------|--------------|
| FP32 CUDA Core | ? | 基准 |
| FP16 Tensor | ? | 1× |
| BF16 Tensor | ? | ~1× |
| INT8 Tensor | ? | ~2× |
| FP8 Tensor | ? | ~2× |
| FP4 Tensor（Blackwell新增） | ? | ~4× |

画出 MMA 操作示意图：A(矩阵, FP16) × B(矩阵, FP16) + C(矩阵, FP32) = D(矩阵, FP32)，标注这是一条Tensor Core指令完成的运算。

### 任务4：理论decode速度完整计算表（40分钟）

用公式 token/s = 896 GB/s ÷ 模型字节数，填写下表：

| 模型 | 精度 | 每参数字节 | 模型大小(GB) | 理论token/s |
|------|------|------------|--------------|-------------|
| Qwen2.5-3B | FP16 | 2B | 6GB | ? |
| Qwen2.5-7B | FP16 | 2B | 14GB | ? |
| Qwen2.5-7B | INT4 | 0.5B | 3.5GB | ? |
| Qwen2.5-14B | INT4 | 0.5B | 7GB | ? |
| Qwen2.5-32B | INT4 | 0.5B | 16GB | ? |

参考答案：3B FP16≈149；7B FP16≈64；7B INT4≈256；14B INT4≈128；32B INT4≈56 tok/s。

**扩展思考**：batch从1增大到N，算术强度从1变为N，吞吐提升的拐点在哪里？用5070Ti的Roofline拐点（约223 FLOPs/Byte）估算：batch需要多大才让7B FP16模型从memory-bound转为compute-bound？

> 参考：需要batch ≈ 223，也就是同时处理223个请求才可能到compute-bound，实际中受显存限制远达不到。

---

## 第三小时：Nsight Systems Profiling 实操（60分钟）

### 任务5：安装并运行profiling（30分钟）

```bash
# 安装 Nsight Systems CLI（如已安装可跳过）
# Ubuntu/Debian:
sudo apt install nsight-systems
# 或从 https://developer.nvidia.com/nsight-systems 下载

# 对 vLLM 推理做 profiling
nsys profile --trace=cuda,nvtx --output=llm_profile \
  python -c "
from vllm import LLM, SamplingParams
llm = LLM(model='你的本地模型路径', gpu_memory_utilization=0.8)
output = llm.generate(['请解释什么是大语言模型'], SamplingParams(max_tokens=80))
print(output[0].outputs[0].text)
"
```

### 任务6：分析 timeline（30分钟）

用 Nsight Systems GUI 打开生成的 `llm_profile.nsys-rep` 文件，完成以下识别：

1. **找到 Prefill 阶段**：时间线上少数几个持续时间长的GEMM kernel（处理整个输入序列）
2. **找到 Decode 阶段**：大量重复的短kernel序列（每个token一轮，约80次循环）
3. **识别两阶段的分界点**：从"少量长kernel"到"大量重复短kernel"的转变处
4. **记录以下数据**：
   - Prefill 阶段总耗时：___ms
   - Decode 阶段总耗时：___ms
   - GPU Utilization 大致水平：___%
   - Decode 阶段每轮 kernel 序列的重复间隔：___ms

截图并标注关键区域，保存备用。

---

## 完成检查

- [ ] CUDA线程层次结构图完成（含调度/通信特性标注）
- [ ] 显存层次金字塔图完成（含容量/带宽/作用域）
- [ ] Tensor Core算力对比表填写完整
- [ ] MMA操作示意图绘制完成
- [ ] 理论decode速度计算表完成（5个场景）
- [ ] Nsight Systems安装并成功运行profiling
- [ ] Timeline中成功识别prefill和decode阶段并截图
