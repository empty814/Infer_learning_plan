# Week 4 · 周二（6.17）：手动量化练习与Outlier问题

> 预计时间：60分钟｜类型：动手推导

## 今日目标
能手算INT4 per-channel量化的完整流程，亲身感受outlier如何破坏量化精度，理解这是SmoothQuant要解决的核心问题。

---

## 快速回顾（5分钟）

**问题**：对称量化和非对称量化的核心区别是什么？哪个计算更快？
> 对称量化以0为中心、无zero_point，计算更快；非对称量化有zero_point偏移，能更好利用整数范围，适合分布不对称（如ReLU后全正值）的数据。对称量化INT4范围为[-7, 7]，共15个离散值。

---

## 精读材料（20分钟）

- 续读昨天的 Hugging Face Quantization 文档，重点看 "Quantization Error" 和 "Outliers" 相关段落
- 可辅助阅读：SmoothQuant论文摘要和Introduction（只看前2段）
  https://arxiv.org/abs/2211.10438
- **重点理解**：outlier是什么，为什么它让per-tensor量化几乎无效

---

## 核心知识点（15分钟）

- **量化误差来源**：round误差（离散化导致的精度损失）+ clamp误差（超出范围的值被截断）
- **Outlier的危害**：某些channel的值极大（如100+），而其他channel只有~0.5；per-tensor量化时scale被outlier主导，小值量化为0，信息全部丢失
- **示例**：向量 [0.1, 0.2, 0.1, 5.0]，scale = 5.0/7 ≈ 0.714，前三个值量化为 round([0.14, 0.28, 0.14]) = [0, 0, 0]，精度崩溃
- **MSE = mean((x - x_hat)^2)**：衡量量化质量的核心指标
- **per-group(128)对outlier的缓解**：将outlier与大量正常值分在不同group，缩小每组的range

---

## 小任务（10分钟）

**手算outlier场景**：给定向量 x = [-3.2, 1.5, 0.7, -2.1]，做对称INT8量化：

1. scale = max(|x|) / 127 = 3.2 / 127 = ?
2. 量化后的整数值 q = round(x / scale) = ?
3. 反量化 x_hat = q × scale = ?
4. 计算绝对误差 |x - x_hat| = ?

> 参考答案：
> 1. scale = 3.2 / 127 ≈ 0.0252
> 2. q = round([-127, 59.5, 27.8, -83.3]) = [-127, 60, 28, -83]
> 3. x_hat = [-3.2, 1.512, 0.706, -2.092]
> 4. |误差| = [0.000, 0.012, 0.006, 0.008]；这个例子没有outlier所以误差很小；如果有一个值是50.0，scale就变为50/127≈0.394，其他值都会量化为0或±1，误差极大。

---

## 自测（5分钟）

**问题1**：如果某一行的值为 [0.1, 0.2, 0.1, 5.0]，INT4对称量化后会出什么问题？
> scale = 5.0/7 ≈ 0.714，前三个小值量化为 round([0.14, 0.28, 0.14]) = [0, 0, 0]，信息全部丢失。这是outlier(5.0)把scale撑大导致小值精度极差，正是SmoothQuant和AWQ要解决的核心问题。

**问题2**：per-channel量化比per-tensor量化在多outlier场景下为什么精度更好？
> per-tensor用全局最大值作为scale，outlier所在channel的大值会影响所有channel的scale。per-channel让每个channel用各自最优的scale，outlier channel只影响自己，不会拉大其他channel的scale，避免了"一颗老鼠屎坏一锅粥"。

---

## 明日预告
明天读SmoothQuant论文：它用一个数学等价变换将outlier从激活值"转移"到权重，优雅解决量化困境。
