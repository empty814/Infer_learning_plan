# Week 15 · 周日（9.7）：综合思考 + Week 15 总结

> 预计时间：180分钟｜类型：深度思考 + 综合总结
> 建议节奏：第一小时补充学习 → 第二小时综合思考 → 第三小时Week总结

## 今日目标
深化对分布式推理系统设计的理解，完成综合思考题，写出两周分布式推理模块的阶段性总结

---

## 第一小时：llama.cpp -ngl实测补充（60分钟）

### 如果有GPU环境，完成实验（60分钟）
下载一个GGUF格式的模型（建议Qwen2.5-7B Q4_K_M），运行完整的-ngl扫描：

```bash
# 假设模型有28层
for ngl in 0 7 14 21 28; do
  echo "=== ngl=$ngl ==="
  ./llama-cli -m model.gguf -ngl $ngl -p "Tell me about transformers" -n 100
done
```

记录数据：

| -ngl | eval speed(tok/s) | prompt eval(tok/s) | 主要瓶颈 |
|------|-----------------|-------------------|---------|
| 0 | | | CPU |
| 7 | | | |
| 14 | | | |
| 21 | | | |
| 28 | | | HBM带宽 |

分析：从PCIe-bound到HBM-bound的转折点在ngl=___

### 如果无GPU环境（备选）
阅读 llama.cpp GitHub 上的 benchmark 页面，找到他人测试的 -ngl 对比数据，分析规律

---

## 第二小时：综合思考题（60分钟）

**思考题1**（20分钟）：如果面试官问"请设计一个服务DeepSeek-V3的推理集群"，你会怎么回答？

参考要点（写出你的方案，不需要和参考完全一致）：
> 参考方向：(1)规模：671B FP8需要约671GB，最少9张H100，实际加上KV cache需要16-32张；(2)Attention用TP=8（节点内NVLink），MoE部分EP=32（跨节点），用InfiniBand互联；(3)Prefill集群和Decode集群分离；(4)利用MLA减少KV Cache显存；(5)Decode集群可以用内存带宽更高的卡（如HBM3代）。

**思考题2**（20分钟）：TP、PP、SP、EP四种并行策略，哪一种对"推理延迟"（而非吞吐）帮助最大？为什么？

> 参考思路：TP对延迟帮助最大——通过将每层计算分配到多卡，可以减少每层的计算时间（但有通信开销）。PP反而可能增加延迟（bubble和pipeline填充时间）。SP不直接影响延迟。EP的延迟主要受all-to-all通信影响。在低并发/低batch size场景（推理服务典型场景），TP是降低延迟的主要手段。

**思考题3**（20分钟）：CPU offload在什么场景下是有意义的选择？有什么替代方案？

> 参考：CPU offload适合：模型必须在单机运行但GPU显存不够、对速度要求不高（如本地个人使用3-5 tok/s可接受）、成本敏感不想买更多GPU。替代方案：量化（把FP16压缩到INT4节省75%显存，优先推荐）、多GPU TP/PP（如果有多张GPU）、使用模型的小版本（7B替代70B）。

---

## 第三小时：Week 15 总结（60分钟）

**完成下面的填空：**

```
Week 15 核心知识地图：

1. 互联带宽关键数字（默写）：
   NVLink(H100)：___ GB/s
   NVLink(A100)：___ GB/s
   PCIe 5.0：___ GB/s
   InfiniBand NDR：___ GB/s
   拓扑感知原则：TP放___，PP放___

2. CPU Offload：
   PCIe有效带宽：约___ GB/s
   14B模型每层权重大小：约___ MB
   搬一层的时间：___ ms
   50%层offload时decode速度上限：约___ tok/s
   量化的额外好处：___

3. DeepSeek-V3关键数字：
   总参数：___B
   每token激活参数：___B
   Expert数量：___个
   部署最低GPU需求（FP8）：约___张H100

4. 并行策略决策原则：
   TP适用：___
   PP适用：___
   EP适用：___
   低延迟优先：优先用___ degree

5. 分布式推理系统综合理解：
   延迟最优：___
   吞吐最优：___
   成本最优：___

本周最大收获：_______________

还没搞清楚的地方：_______________
```

---

## 下周预告
Week 16 进入Triton算子开发：从Vector Addition开始，掌握Triton编程模型的核心API，学习Fused Softmax和RMSNorm的实现
