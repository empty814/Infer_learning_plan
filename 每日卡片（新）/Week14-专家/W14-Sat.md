# Week 14 · 周六（8.30）：实操深化——矩阵切分图 + 通信量计算 + Ring All-Reduce

> 预计时间：180分钟｜类型：综合实操
> 建议节奏：第一小时画矩阵切分图 → 第二小时通信量计算 → 第三小时Ring All-Reduce + 互联带宽

## 今日目标
把本周的并行策略全部用图表输出，完成通信量的定量计算，理解Ring All-Reduce算法

---

## 第一小时：矩阵切分图（60分钟）

### 任务1：MLP层TP切分图（25分钟）
假设 hidden_size=8, intermediate_size=16, TP=2，手画矩阵切分图：

第一个Linear（Column Parallel）：
- W1原始形状：8×16
- GPU0分到：W1_0形状 = ___（切分方式：按列）
- GPU1分到：W1_1形状 = ___
- 输入X(batch×8)：每卡都持有完整输入
- GPU0输出Y_0形状 = ___
- GPU1输出Y_1形状 = ___

第二个Linear（Row Parallel）：
- W2原始形状：16×8
- GPU0分到：W2_0形状 = ___（切分方式：按行）
- GPU1分到：W2_1形状 = ___
- GPU0计算：Z_0 = Y_0 × W2_0，形状 = ___
- GPU1计算：Z_1 = Y_1 × W2_1，形状 = ___
- All-Reduce: Z = Z_0 + Z_1

验证：Z的计算等价于完整的X×W1×W2 ✓

### 任务2：Attention层TP切分图（20分钟）
假设 num_heads=32, head_dim=128, TP=4，手画切分方式：
- 每卡负责 32/4 = ___ 个head
- Q/K/V权重矩阵各从(4096×4096)变为每卡(4096×___)
- 标注哪一步需要all-reduce（输出投影后）

### 任务3：PP流水线时序图（15分钟）
p=4, m=4，画出流水线时序图：
- 横轴：时间步，纵轴：4个stage（GPU0-GPU3）
- 用字母F(forward)标注每个时间步的操作
- 阴影标注bubble区域
- 计算并标注bubble ratio = ___

---

## 第二小时：通信量计算（60分钟）

### 任务4：TP All-Reduce通信量（20分钟）
70B模型，hidden_size=8192，TP=4，batch×seq=2048，fp16

每层forward的all-reduce次数：2次（Attention后+MLP后）

每次all-reduce的tensor_size = 2048 × 8192 × 2B = ___ MB

每次通信量 = 2 × (3/4) × tensor_size = ___ MB

每层总通信量 = ___ MB × 2 = ___ MB

80层总通信量 = ___ MB × 80 = ___ GB

NVLink(900GB/s)下总通信时间 ≈ ___ ms

### 任务5：PP Bubble Ratio分析（20分钟）
填写表格：

| p | m | Bubble Ratio | 要降到<10%，m至少多少 |
|---|---|-------------|---------------------|
| 4 | 4 | | |
| 4 | 8 | | |
| 4 | 16 | | |
| 8 | 8 | | |

参考答案：
- p=4,m=4: 43%，m=4,需m>27使<10%
- p=4,m=8: 27%，p=4,m=16: 16%，p=8,m=8: 7/(7+8)=47%

### 任务6：EP All-to-All通信量（20分钟）
MoE模型，EP=8，batch×seq=4096 tokens，hidden=4096，fp16，top-2路由

理想均匀时每卡本地tokens = 4096/8 = ___ tokens

每token发送量 = 4096 × 2B = ___ KB

每卡需要发送给其他7张卡的token总量（粗算）：
- 每卡本地512 tokens，每token路由到2个expert
- 本卡expert约处理512×2=1024 tokens，其中来自本卡的 ≈ 512×2/8=128，来自其他卡的 ≈ 896
- 单次all-to-all发送量约 ≈ 4096 × 2 × (7/8) × 8KB = ___ MB

两次all-to-all（分发+收集）：___ MB

InfiniBand NDR(50GB/s)下：___ ms

---

## 第三小时：Ring All-Reduce + 互联带宽（60分钟）

### 任务7：手动模拟Ring All-Reduce（30分钟）
N=4张卡，每卡有数据 [A0,A1,A2,A3]，[B0,B1,B2,B3]，[C0,C1,C2,C3]，[D0,D1,D2,D3]

**Reduce-Scatter阶段（3步）**：
- 步骤1：每卡发一个chunk给右邻，接收左邻的chunk并累加
- 步骤2：继续传递，再次累加
- 步骤3：完成，每卡持有一个chunk的完整归约结果

**All-Gather阶段（3步）**：
- 继续沿环传递完整chunk，每步广播

验证：最终每卡都有 [A0+B0+C0+D0, A1+B1+C1+D1, A2+B2+C2+D2, A3+B3+C3+D3] ✓

总共需要 2×(N-1) = ___ 步

### 任务8：互联带宽对比表（30分钟）
填写并记忆以下关键数字：

| 互联类型 | 带宽（双向）| 延迟 | 适合的并行策略 |
|---------|-----------|------|-------------|
| NVLink(H100) | 900GB/s | ~μs | TP, SP |
| NVLink(A100) | 600GB/s | ~μs | TP, SP |
| PCIe 5.0 | 64GB/s | ~μs | Offload |
| InfiniBand NDR | 50GB/s(单向) | ~1-5μs | PP, EP |
| RoCE v2 | ~50GB/s | ~2-10μs | PP, EP |

计算：1GB数据通过NVLink(A100) vs InfiniBand NDR各需要多少时间？比值是多少？

---

## 完成Checklist
- [ ] MLP矩阵切分图画完，形状标注正确
- [ ] Attention切分图画完
- [ ] PP时序图画完，bubble区域标注清晰
- [ ] TP通信量计算正确
- [ ] PP bubble ratio表格填写完整
- [ ] Ring All-Reduce模拟完成，步骤正确
- [ ] 互联带宽对比表填写完整，关键数字记住
