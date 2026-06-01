# Week 8 · 周三（7.16）：Online Softmax推导

> 预计时间：60分钟｜类型：数学推导

## 今日目标
能手推online softmax的两块合并公式，理解如何在一次pass中完成分block的softmax计算

---

## 快速回顾（5分钟）

**问题**：FlashAttention的局部S矩阵（Br×Bc）保存在哪里？处理完这个block后是否会写回HBM？

> 局部S矩阵（大小Br×Bc，如128×192=48KB）保存在SRAM中。计算完对应的局部softmax和乘V后就丢弃，永远不写回HBM。这就是FA避免O(N²) HBM写入的关键。

---

## 精读材料（20分钟）

- FlashAttention论文 Section 3.1（Online Softmax部分）：https://arxiv.org/abs/2205.14135
- **只需读**：公式(1)-(5)及其推导说明（两个block合并的公式推导）
- 重点关注：m_new、l_new的含义是什么？output rescale公式中e^(m_old-m_new)因子的作用？

---

## 核心知识点（15分钟）

- **标准softmax需要两次pass**：第一次求全局max m，第二次算exp sum和归一化，不可避免地需要两次遍历数据
- **两个block合并的核心公式**：
  - m_new = max(m_1, m_2)（全局max取两者最大值）
  - l_new = e^(m_1 - m_new) × l_1 + e^(m_2 - m_new) × l_2（换底后相加）
  - O_new：原输出需要rescale：O_old × (l_old × e^(m_old - m_new)) / l_new（补偿分母变化）
- **换底因子e^(m_old - m_new)的含义**：由于全局max更新，之前的exp sum是以m_old为基准的，需要乘以e^(m_old - m_new)换算到m_new基准；这个因子≤1（数值稳定）
- **rescale的开销**：O(Br×d)，相比block计算O(Br×Bc×d)完全可以忽略（约1/Bc ≈ 0.5%）

---

## 小任务（10分钟）

**小验证**：设 x = [2, 4, 1, 5]，分成block A=[2,4] 和 block B=[1,5]。先分别计算block A和B的局部统计量(m_A, l_A)和(m_B, l_B)，再用合并公式计算全局(m, l)，与直接对[2,4,1,5]做softmax的分母对比，看是否一致。

> 参考答案：m_A=4, l_A=e^(-2)+e^0=e^{-2}+1≈1.135；m_B=5, l_B=e^{-4}+e^0≈1.018；m_new=5；l_new=e^{4-5}×1.135 + e^{5-5}×1.018 = 0.368×1.135 + 1×1.018 ≈ 0.418 + 1.018 = 1.436。直接算：softmax([2,4,1,5])的分母 = e^{2}+e^4+e^1+e^5 = 7.389+54.6+2.718+148.4 = 213.1。以m=5为基准：e^{-3}+e^{-1}+e^{-4}+e^0 ≈ 0.05+0.368+0.018+1 = 1.436，一致。

---

## 自测（5分钟）

**问题1**：为什么rescale因子e^(m_old - m_new)总是≤1？这有什么好处？

> 因为m_new = max(m_old, m_j) ≥ m_old，所以m_old - m_new ≤ 0，exp(m_old - m_new) ≤ 1。好处：数值稳定，不会出现exp爆炸；rescale是在缩小之前的值，不会引入溢出。

**问题2**：合并两个block时l_new的公式是什么？请解释每一项的含义。

> l_new = e^(m_1-m_new) × l_1 + e^(m_2-m_new) × l_2。l_1是以m_1为基准的局部exp sum，e^(m_1-m_new)是换底因子（将l_1从m_1基准换到m_new基准），两项相加得到以m_new为基准的全局exp sum。

---

## 明日预告
明天分析FlashAttention的IO复杂度，推导为什么FA能将HBM访问从O(N²)降到O(N²d²/M)。
