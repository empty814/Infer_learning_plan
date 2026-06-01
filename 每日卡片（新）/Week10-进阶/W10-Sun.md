# Week 10 · 周日（8.3）：投机解码实验分析 + 综合总结

> 预计时间：180分钟

---

## 实验任务（60分钟）

### batch size对投机解码影响的实验

**目标**：验证投机解码在不同batch size下的加速效果，理解memory-bound到compute-bound的转变

**如果昨天的实验已经跑通**，继续进行batch size对比实验：

```python
import aiohttp, asyncio, time

async def send_request(session, prompt, port):
    async with session.post(
        f"http://localhost:{port}/v1/completions",
        json={"prompt": prompt, "max_tokens": 200, "temperature": 0}
    ) as resp:
        return await resp.json()

async def test_batch(batch_size, port, name):
    prompt = "请详细解释量子力学的基本原理和应用，包括量子叠加、量子纠缠等概念。"
    prompts = [prompt] * batch_size

    async with aiohttp.ClientSession() as session:
        start = time.time()
        tasks = [send_request(session, p, port) for p in prompts]
        results = await asyncio.gather(*tasks)
        elapsed = time.time() - start

    total_tokens = sum(r["usage"]["completion_tokens"] for r in results)
    per_req = total_tokens / batch_size / elapsed
    print(f"{name}, batch={batch_size}: {total_tokens/elapsed:.1f} total tokens/s, "
          f"{per_req:.1f} per-req tokens/s, 总{elapsed:.1f}s")
    return per_req

# 运行测试
for bs in [1, 2, 4]:
    baseline = asyncio.run(test_batch(bs, 8000, "Baseline"))
    spec = asyncio.run(test_batch(bs, 8001, "Speculative"))
    print(f"  加速比: {spec/baseline:.2f}x\n")
```

**预期结果表格**（实验后填写 或 理论分析）：

| batch_size | Baseline per-req tokens/s | 投机 per-req tokens/s | 加速比 |
|-----------|--------------------------|---------------------|------|
| 1 | | | 预期~2x |
| 2 | | | 预期~1.5x |
| 4 | | | 预期~1.2x |

**理论分析**（无GPU时）：
- batch=1：Decode严重memory-bound，算术强度≈1 FLOP/Byte，投机解码把多步merge为一步，加速明显
- batch=4：算术强度≈4 FLOP/Byte，仍低于A100拐点156，投机仍有收益但递减
- batch=16+：算术强度≈16+，逐渐compute-bound，投机收益趋近于0甚至为负

---

## 综合思考（30分钟）

**问题1**：EAGLE和经典投机解码相比，在接受率（α）上有什么本质优势？为什么feature级的draft能带来更高的接受率？

> 参考思路：经典投机解码的draft是基于小模型的（参数少、表达能力弱），与大模型的分布天然存在差距，α通常在0.6-0.75。EAGLE的draft网络以Target的hidden state为输入，直接在Target的feature空间中做预测，相当于"Target用自身的中间层信息预测自己的后续输出"，分布更接近Target，α通常达0.8-0.9。更高α意味着更长的接受链（E = (1-α^(K+1))/(1-α)急速增长）。同时feature级的连续预测对小误差有一定鲁棒性（即使h'_{t+1}有微小偏差，LM Head解码出的token可能仍然正确），进一步提升了实际接受率。

**问题2**：MTP（DeepSeek-V3中）和Medusa都在Target模型上添加额外预测头，两者有什么本质区别？各自的接受率为什么不同？

> 参考思路：训练时机是根本区别。MTP在预训练阶段就训练多token prediction head，head和主模型共同优化，主模型的hidden state在训练时就被"优化"成同时支持next-token和multi-token预测的表示，head天然对齐Target（因为就是Target的一部分），接受率高（~0.8-0.9）。Medusa在已有模型上做post-training，backbone的hidden state是为single next-token prediction优化的，额外head需要从这个"没有针对性优化"的hidden state中学习多步预测，对齐度较低，接受率约0.6-0.7。本质区别：MTP是"原生多token"，Medusa是"事后添加多token"。

**问题3**：假设你要在一个已部署的Llama-3-70B推理系统上快速提升单用户对话响应速度（batch=1），且没有时间重训或大规模后训练，你会优先选择哪个投机解码方案？需要注意什么？

> 参考思路：最快的方案是经典投机解码——找一个已有的Llama-3-8B作为draft，直接配置vLLM的`--speculative-model`参数，零训练成本，1小时内可以上线。注意事项：(1) 确保70B和8B是相同tokenizer（同系列通常兼容）；(2) 检查显存——70B FP16约140GB（需要多张A100），加8B（16GB）需要额外一张卡；(3) 测试几种典型prompt的接受率，如果α < 0.6说明8B和70B分布差距太大，效果会很有限；(4) K值建议先用5，如果接受率高可以增到7，接受率低则减到3。

---

## Week 10 总结（30分钟）

请完成以下填空框架：

**本周核心概念**：
- 投机解码的三步流程：____
- 加速的根本原因：把多次____操作合并为一次____操作
- 加速比公式（忽略draft开销）：E = ____，各变量含义：α=____，K=____
- 验证算法的接受概率：min(1, ____) ；拒绝后的修正分布：____
- Medusa与经典投机解码的核心差异：____
- EAGLE与Medusa的核心差异：____
- EAGLE-2相比EAGLE-1的改进：____

**重要数字**：
- batch=1时7B模型的GPU利用率（无投机解码）：约____%
- α=0.7, K=5时理论加速比：约____x
- α=0.8, K=5时理论加速比：约____x
- EAGLE-2在Vicuna-7B上的实测加速比：____x
- 投机解码在batch多大时收益接近零：batch≥____

**本周最重要的认知**：
（用1-2句话）

**本周疑问**：
（记录待解答的问题）

---

> 参考答案：
> 三步：Draft猜K个token → Target验证K个 → 接受/拒绝（修正分布重采样）
> memory-bound的串行Decode合并为compute-bound的并行验证
> E = (1-α^(K+1))/(1-α)；α=单token平均接受率；K=每步draft的token数
> min(1, p(x)/q(x))；max(0, p-q)/Σmax(0,p-q)
> Medusa无需独立小模型，从Target自身hidden state预测，需要后训练head
> EAGLE用feature级（hidden state）做draft输入，连续空间比离散token信息更丰富
> EAGLE-2根据confidence动态展开树节点，高confidence路径多分配budget
> 数字：<1%（约0.006×100%）；~3.08x；~3.69x；3.5x；batch≥16
