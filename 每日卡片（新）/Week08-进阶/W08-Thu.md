# Week 8 · 周四（7.17）：FlashAttention IO复杂度分析

> 预计时间：60分钟｜类型：理论推导

## 今日目标
能推导FlashAttention的IO复杂度O(N²d²/M)，理解这个公式中每个参数的作用，以及FA何时趋近最优

---

## 快速回顾（5分钟）

**问题**：Online Softmax中，如果block 1的统计量是(m_1=4, l_1=2.0)，block 2的统计量是(m_2=6, l_2=1.5)，合并后的m_new和l_new是多少？

> m_new = max(4, 6) = 6。l_new = e^(4-6) × 2.0 + e^(6-6) × 1.5 = e^{-2} × 2.0 + 1 × 1.5 = 0.135 × 2.0 + 1.5 = 0.271 + 1.5 = 1.771。

---

## 精读材料（20分钟）

- FlashAttention论文 Theorem 2（Section 3.2）：https://arxiv.org/abs/2205.14135
- **只需读**：Theorem 2的陈述 + Proposition 3-4（IO下界的证明思路）
- 重点关注：外循环次数和内循环次数各是多少？每次内循环读了什么、写了什么？

---

## 核心知识点（15分钟）

- **FA总HBM访问量推导**：
  - Bc = M/(4d)（由SRAM约束决定）
  - 外循环N/Bc次，每次读KV：2×Bc×d → 总读KV = 2×(N/Bc)×Bc×d = 2Nd（只读一遍）
  - 内循环(N/Bc)×(N/Br)次，每次读Q(Br×d)写O(Br×d) → 总 ≈ 2×(N/Bc)×N×d = 2N²d/Bc
  - 代入Bc = M/(4d)：总IO ≈ 2N²d/(M/4d) = 8N²d²/M → O(N²d²/M)
- **与标准attention对比**：标准attention IO = O(N²)；FA IO = O(N²d²/M)，当M >> d²时FA更优
- **FA IO下界**：论文证明任何精确attention算法的IO下界为Ω(N²d²/M)，FA是渐近最优的
- **FA最优的条件**：当M ≥ Nd（SRAM能装下整行Q或K），IO可降到O(Nd)——即只读写一遍Q/K/V/O

---

## 小任务（10分钟）

**推导验证**：N=8192, d=128, M=192KB（19.6万Bytes），FP16。
1. 计算Bc = M/(4d×2B) = 196608/(4×128×2) = 192（tokens）
2. 标准attention IO ≈ 4N² × 2B = 4 × 8192² × 2B ≈ 536MB（每个head）
3. FA IO ≈ 2Nd + 2N²d/Bc = 2×8192×128×2B + 2×8192²×128/192×2B ≈ ？（计算具体值）

> 参考答案：2Nd×2B = 2×8192×128×2 = 4MB（读KV）；2N²d/Bc×2B = 2×8192²×128/192×2 ≈ 73MB（读写Q和O）；总FA IO ≈ 77MB。加速比 ≈ 536MB / 77MB ≈ 7x（理论IO减少约7倍）。

---

## 自测（5分钟）

**问题1**：FA的IO复杂度O(N²d²/M)中，M代表什么？这个复杂度何时退化为O(Nd)？

> M是SRAM（on-chip memory）的大小。当M ≥ N×d×4（SRAM能放下整行的Q/K/V各一个block）时，Bc = N，外循环只需1次，IO退化为O(Nd)，即只需要读写Q/K/V/O各一次。实际中M远小于Nd，所以IO在O(Nd)和O(N²)之间。

**问题2**：FA论文证明了IO下界为Ω(N²d²/M)，这意味着什么？

> 意味着对于精确attention（不做近似），不可能有算法的HBM访问量低于这个量级。FlashAttention达到了这个下界，因此是IO最优的——任何后续改进只能在常数因子或其他维度（如FLOPs效率、并行度）上优化。

---

## 明日预告
明天学习FlashAttention-2的三大改进：循环重排、减少非matmul FLOPs、改进warp并行策略，理解为什么能达到约2倍加速。
