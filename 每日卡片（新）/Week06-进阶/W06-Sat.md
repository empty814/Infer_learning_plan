# Week 6 · 周六（7.5）：KV Cache优化综合实操

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第1小时 手绘图表+计算练习 → 第2小时 vLLM源码阅读 → 第3小时 实验验证+数据记录

## 今日目标
完成KV Cache全套动手任务：手绘Block Table和GQA注意力示意图，阅读vLLM block_manager.py核心逻辑，实验验证prefix caching加速效果，测试FP8 KV Cache对最大上下文的扩展效果。

---

## 第一小时：图表绘制 + 公式计算（60分钟）

### 任务1：KV Cache大小对比计算表（20分钟）

填写以下计算表格（LLaMA-3-8B：32层，8 KV heads，head_dim=128，FP16=2bytes）：

| 场景 | seq_len | batch | 总KV Cache |
|------|---------|-------|-----------|
| 基础对话 | 2048 | 1 | = 2×32×8×128×2048×1×2 = ___ MB |
| 长上下文 | 32768 | 1 | = ___ GB |
| 中等并发 | 4096 | 8 | = ___ GB |
| 高并发服务 | 2048 | 64 | = ___ GB |
| StreamingLLM (生成10K) | 1028 | 1 | = ___ MB |

参考答案：
- 基础对话：2×32×8×128×2048×2 = 256 MB
- 长上下文：32768 × 128KB = 4 GB
- 中等并发：4096 × 128KB × 8 = 4 GB
- 高并发：2048 × 128KB × 64 = 16 GB（等于模型本身16GB！）
- StreamingLLM：1028 × 128KB ≈ 128.5 MB（节省90%）

### 任务2：手绘 PagedAttention Block Table（20分钟）

在纸上画出以下场景的Block Table示意图（block_size=16）：

**场景**：GPU上有20个Physical Blocks（编号0-19），3个请求：
- 请求A：48个token → 3个Logical Blocks → 映射到 Physical Block 7, 2, 15
- 请求B：32个token → 2个Logical Blocks → 映射到 Physical Block 4, 9
- 请求C：与A共享前2个Logical Blocks（Prefix Sharing）→ 自己新增1个在 Physical Block 11

画出：
1. 每个请求的Logical Block Table（指向Physical Block的指针）
2. Physical Block的分配状态（占用/空闲）
3. Shared Blocks的ref_count（请求A和C共享的Block，ref_count=2）

标注：如果请求C要向共享Block追加内容，哪个步骤触发Copy-on-Write？

### 任务3：GQA注意力头关系图（20分钟）

画出以下两种架构的Q/K/V head连接关系：

**MHA（Q=8，KV=8）**：每个Q head连接独立的K/V head（8对8）

**GQA（Q=8，KV=2，G=4）**：每4个Q heads共享1对K/V head

在图上标注：
- MHA的KV Cache大小：8 × X
- GQA的KV Cache大小：2 × X（G=4时节省75%）
- 哪种设计在高并发时能支持更多请求？（GQA，4倍）

---

## 第二小时：vLLM Block Manager 源码阅读（60分钟）

### 任务4：克隆并定位关键文件（10分钟）

```bash
git clone https://github.com/vllm-project/vllm.git --depth=1
# 定位关键文件
ls vllm/core/block_manager*.py
# 或者
find vllm/ -name "block_manager*" -type f
```

如果克隆太慢，可以直接在GitHub网页上浏览：
https://github.com/vllm-project/vllm/blob/main/vllm/core/block_manager.py

### 任务5：阅读 BlockAllocator 和 BlockSpaceManager（30分钟）

**重点阅读以下方法，理解每个方法的作用和触发时机：**

```python
# BlockAllocator：物理Block分配器
class BlockAllocator:
    def __init__(self, num_blocks):   # 初始化free_blocks池
        ...
    def allocate(self):               # 从free_blocks弹出一个Block
        ...
    def free(self, block):            # Block回收到free_blocks
        ...

# BlockSpaceManager：整体KV Cache管理器
class BlockSpaceManager:
    def allocate(self, seq_group):    # 新请求到达，为其分配Physical Blocks
        ...
    def can_append_slots(self, seq):  # 生成新token前，检查是否有空间
        ...
    def free(self, seq):              # 请求完成，释放其所有Blocks
        ...
```

**记录答案**（从源码中找）：
1. `can_append_slots` 返回 False 时，Scheduler 会做什么？（查看 scheduler.py 中的处理逻辑）
2. `allocate` 方法在 prefix caching 开启时有何不同？（查找 `enable_prefix_caching` 相关代码）
3. `free` 方法为什么不直接把 Block 放回 free_blocks，而是先检查 ref_count？

### 任务6：画 Block 生命周期时序图（20分钟）

画一个时序图，展示一个请求从到达到完成的 Block 生命周期：

```
请求到达 ──→ block_manager.allocate() → Physical Blocks 分配（从free_blocks弹出）
    │
每步生成 ──→ can_append_slots() 检查 → 如果当前Block满了，append_slots() 分配新Block
    │
请求完成 ──→ block_manager.free() → ref_count-- → ref_count=0 时回收到 free_blocks
    │
（如有Preemption）──→ 将低优先级请求的 Blocks swap 到 CPU 或 recompute
```

---

## 第三小时：实验验证（60分钟）

### 任务7：Prefix Caching 加速实验（30分钟）

```python
import requests, time

url = "http://localhost:8000/v1/chat/completions"  # 已启动的 vLLM 服务

# 构建一个较长的 system prompt（约500 tokens，确保多个Block被缓存）
system_prompt = """你是一个专业的大语言模型推理优化专家，精通以下技术：
1. 量化技术：GPTQ、AWQ、FP8量化原理和工程实践
2. KV Cache优化：PagedAttention、GQA、StreamingLLM、H2O等方法
3. 推理框架：vLLM、SGLang、TensorRT-LLM的架构设计和使用
4. 性能分析：Roofline Model、Nsight Systems等工具的使用
你需要根据用户的问题，提供准确、详细的技术解答。""" * 5  # 重复5次确保足够长

def single_request(user_msg):
    start = time.time()
    resp = requests.post(url, json={
        "model": "model",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg}
        ],
        "max_tokens": 50
    })
    elapsed = time.time() - start
    return elapsed

# 第一次请求（无缓存）
t1 = single_request("什么是量化技术？")
print(f"第1次（无缓存）TTFT: {t1:.3f}s")

# 第二次请求（system prompt 应该被缓存）
t2 = single_request("什么是PagedAttention？")
print(f"第2次（有缓存）TTFT: {t2:.3f}s")

# 第三次请求
t3 = single_request("解释GQA的优势")
print(f"第3次（有缓存）TTFT: {t3:.3f}s")

print(f"\n缓存加速比（第1次/第2次）: {t1/t2:.1f}x")
```

记录结果：
- 第1次（无缓存）TTFT: ___ s
- 第2次（有缓存）TTFT: ___ s
- 加速比: ___x

**注意**：vLLM 需要启动时加 `--enable-prefix-caching` 才能开启跨批次 Prefix Caching。

### 任务8：FP8 KV Cache 最大上下文测试（30分钟）

分别启动两个 vLLM 实例（FP16 KV 和 FP8 KV），测试最大支持的上下文长度：

```bash
# 配置A：FP16 KV Cache
python -m vllm.entrypoints.openai.api_server \
    --model ./你的量化模型 \
    --quantization awq \
    --port 8001 \
    --gpu-memory-utilization 0.9

# 配置B：FP8 KV Cache
python -m vllm.entrypoints.openai.api_server \
    --model ./你的量化模型 \
    --quantization awq \
    --kv-cache-dtype fp8 \
    --port 8002 \
    --gpu-memory-utilization 0.9
```

观察启动日志，记录：
- 配置A FP16 KV：`num_gpu_blocks` = ___，对应最大 tokens = ___ × 16（block_size）
- 配置B FP8 KV：`num_gpu_blocks` = ___，对应最大 tokens = ___

FP8 KV 的 num_gpu_blocks 应该约是 FP16 的 2 倍，验证理论是否符合实测。

---

## 完成检查

- [ ] KV Cache大小计算表（5个场景）完成并核对答案
- [ ] PagedAttention Block Table手绘完成（含ref_count和COW触发点）
- [ ] GQA注意力头关系图绘制完成（MHA vs GQA对比）
- [ ] vLLM block_manager.py三个核心方法作用描述完成
- [ ] Block生命周期时序图绘制完成
- [ ] Prefix Caching加速实验完成，记录TTFT对比数据
- [ ] FP8 KV Cache最大上下文测试完成，记录num_gpu_blocks对比
- [ ] 验证FP8 KV的num_gpu_blocks是否约为FP16的2倍
