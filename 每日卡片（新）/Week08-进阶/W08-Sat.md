# Week 8 · 周六（7.19）：FlashAttention——综合实操

> 预计时间：180分钟｜类型：综合实操

## 今日目标
- 完整推导标准attention的HBM读写量
- 完整推导FA v1的IO复杂度O(N²d²/M)
- 手推Online Softmax合并公式并数值验证
- 对比FA v1/v2/v3的技术路线演进图

---

## 第一小时（60分钟）

### 任务1：标准attention完整HBM读写量推导（30分钟）

从第一步开始，逐步写出每一步的读写量：

**Step 1 计算S = QK^T**：
- 读：Q矩阵(N×d×2B) + K矩阵(N×d×2B)
- 写：S矩阵(N×N×2B)
- 本步读写量 = 2×N×d×2 + N²×2 Bytes

**Step 2 计算P = softmax(S)**：
- 读：S矩阵(N×N×2B)
- 写：P矩阵(N×N×2B)
- 本步读写量 = 2×N²×2 Bytes

**Step 3 计算O = PV**：
- 读：P矩阵(N×N×2B) + V矩阵(N×d×2B)
- 写：O矩阵(N×d×2B)
- 本步读写量 = N²×2 + 2×N×d×2 Bytes

**汇总**：
- 总读 = 2Nd + 2N² + N² + Nd = 3Nd + 3N² Bytes × 2
- 总写 = N² + N² + Nd = 2N² + Nd Bytes × 2
- **总HBM访问 ≈ 4N² + 4Nd = O(N²)（当N >> d时）**

**代入数值**（N=8192, d=128, FP16, 单head）：
- 4×8192²×2B + 4×8192×128×2B = 536MB + 8MB ≈ 544MB（单head）
- 32 heads × 544MB ≈ 17GB（整个attention前向）

### 任务2：FA v1 IO复杂度完整推导（30分钟）

设SRAM大小M，d = head dimension，Bc = ceil(M/(4d))，Br = min(Bc, d)

**Step 1 外循环读KV总量**：
- 外循环 N/Bc 次
- 每次外循环读一个K block(Bc×d) + 一个V block(Bc×d)
- 每个KV block读一次，共读(N/Bc)次
- 总读KV = (N/Bc) × 2Bc×d×2B = 2Nd×2B

**Step 2 内循环读Q写O总量**：
- 共(N/Bc) × (N/Br)次内循环
- 每次读Q block(Br×d)，写O block(Br×d)
- 总读写Q+O = (N/Bc)×(N/Br) × 2×Br×d×2B = (N/Bc)×N×d×4B = N²×4B/Bc

**Step 3 代入Bc化简**：
- Bc = M/(4d) → N²×4B/Bc = N²×4B×4d/M = 16N²d/M Bytes
- 总IO = 2Nd×2B + 16N²d/M Bytes = O(N²d/M) 当N >> M/(4d²)时

**更精确（含d²项）**：
- 总FA IO = O(N²d²/M)（论文证明的精确形式）

**数值对比**（N=8192, d=128, M=192KB=196608B）：
- Bc = 196608/(4×128×2) = 192（与前面一致）
- 总FA IO ≈ 2×8192×128×2B + 8192²×128/192×4B ≈ 4MB + 73MB = 77MB（单head）
- 加速比（IO层面）= 544MB / 77MB ≈ 7x

---

## 第二小时（60分钟）

### 任务3：Online Softmax完整推导与数值验证（40分钟）

**数学推导（不看笔记）**：

设有N个元素 s_1, ..., s_N，分成K个block：B_1=[s_1..s_{n1}], B_2=[s_{n1+1}..s_{n2}], ...

**从头推导两块合并公式**：

1. 标准softmax：softmax(x)_i = exp(x_i - m) / Σexp(x_j - m)，其中m = max(x_j)

2. Block 1局部统计：m_1 = max(B_1), l_1 = Σ_{i in B_1} exp(s_i - m_1)

3. Block 2局部统计：m_2 = max(B_2), l_2 = Σ_{j in B_2} exp(s_j - m_2)

4. 全局max：m = max(m_1, m_2)

5. 全局sum（换底推导）：
   Σ_{all} exp(s - m)
   = Σ_{B_1} exp(s_i - m) + Σ_{B_2} exp(s_j - m)
   = Σ_{B_1} exp(s_i - m_1) × exp(m_1 - m) + Σ_{B_2} exp(s_j - m_2) × exp(m_2 - m)
   = exp(m_1 - m) × l_1 + exp(m_2 - m) × l_2
   = **l_new = e^(m_1-m) × l_1 + e^(m_2-m) × l_2** ✓

6. Output rescale（O_1是用局部分母l_1算的局部输出）：
   全局softmax后block 1的贡献 = (l_1/l) × e^(m_1-m) × O_1
   因此：O_new = [l_1 × e^(m_1-m) × O_1 + l_2 × e^(m_2-m) × O_2] / l_new ✓

**数值验证**：
x = [3, 1, 4, 1, 5, 9, 2, 6]，分成A=[3,1,4,1] 和 B=[5,9,2,6]

Block A：m_A = 4, l_A = e^{-1} + e^{-3} + e^0 + e^{-3} = 0.368 + 0.050 + 1.0 + 0.050 = 1.468
Block B：m_B = 9, l_B = e^{-4} + e^0 + e^{-7} + e^{-3} = 0.018 + 1.0 + 0.001 + 0.050 = 1.069

合并：m_new = 9
l_new = e^{4-9} × 1.468 + e^{9-9} × 1.069 = e^{-5} × 1.468 + 1.0 × 1.069
= 0.00674 × 1.468 + 1.069 = 0.00990 + 1.069 = 1.079

直接验证（以m=9为基准）：
l_direct = e^{3-9}+e^{1-9}+e^{4-9}+e^{1-9}+e^{5-9}+e^{9-9}+e^{2-9}+e^{6-9}
= e^{-6}+e^{-8}+e^{-5}+e^{-8}+e^{-4}+1+e^{-7}+e^{-3}
≈ 0.00248+0.000335+0.00674+0.000335+0.01832+1+0.000912+0.04979 = 1.079 ✓

### 任务4：FA v1 vs v2对比伪代码（20分钟）

写出两个版本的循环结构，并标注关键差异：

```
FA v1（外KV内Q）:
for j in range(N/Bc):  # 外循环：KV blocks
    load K_j, V_j from HBM → SRAM
    for i in range(N/Br):  # 内循环：Q blocks
        load Q_i from HBM → SRAM
        S_ij = Q_i × K_j^T  # 局部S，存在SRAM
        update O_i using online softmax  # 增量更新
        write O_i to HBM  # 每次外循环都写回（共N/Bc次！）

FA v2（外Q内KV）:
for i in range(N/Br):  # 外循环：Q blocks
    load Q_i from HBM → SRAM（只加载一次！）
    for j in range(N/Bc):  # 内循环：KV blocks
        load K_j, V_j from HBM → SRAM
        S_ij = Q_i × K_j^T  # 局部S，存在SRAM
        update running (m_i, l_i, O_i)  # 不写回HBM
    做最终rescale（一次除法）
    write O_i to HBM  # 只写回一次！
```

关键差异：v2的O_i只写回1次 vs v1写回N/Bc次（≈43次）。

---

## 第三小时（60分钟）

### 任务5：FA技术演进时间线图（30分钟）

画出从标准Attention到FA v1/v2/v3的演进路线，每个节点标注：解决的核心问题 + 关键技术 + 效果量化

```
标准Attention（2017）
├── 问题：N×N矩阵必须写入HBM，IO = O(N²)
│
↓ 2022
FlashAttention v1
├── 关键技术：Tiling + Online Softmax + Recomputation
├── 解决：IO从O(N²)→O(N²d²/M)，约7x IO减少
├── 效果：A100上约3-4x端到端加速，硬件利用率25-40%
│
↓ 2023
FlashAttention v2
├── 关键技术：交换循环顺序 + 减少非matmul + 改进warp并行
├── 解决：提高硬件计算利用率
├── 效果：硬件利用率50-73%，比v1快约2x
│
↓ 2024
FlashAttention v3
├── 关键技术：Warp Specialization + Software Pipelining + FP8支持
├── 解决：利用H100异步硬件特性（TMA/WGMMA）
├── 效果：H100上接近硬件上限
```

### 任务6：FA vs 标准Attention实测对比（如有GPU）（30分钟）

```python
import torch
import time
import math

def standard_attention(q, k, v):
    """标准attention实现"""
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # N×N矩阵
    attn = torch.softmax(scores, dim=-1)
    return torch.matmul(attn, v)

# 测试参数
B, H, N, d = 1, 32, 4096, 128
q = torch.randn(B, H, N, d, dtype=torch.float16, device='cuda')
k = torch.randn(B, H, N, d, dtype=torch.float16, device='cuda')
v = torch.randn(B, H, N, d, dtype=torch.float16, device='cuda')

# 标准attention
torch.cuda.synchronize()
start = time.time()
for _ in range(100):
    out_std = standard_attention(q, k, v)
torch.cuda.synchronize()
t_std = (time.time() - start) / 100

# FlashAttention（需要安装flash-attn）
# from flash_attn import flash_attn_func
# start = time.time()
# for _ in range(100):
#     out_fa = flash_attn_func(q, k, v)
# t_fa = (time.time() - start) / 100

print(f"标准Attention: {t_std*1000:.2f}ms")
# print(f"FlashAttention: {t_fa*1000:.2f}ms, 加速比: {t_std/t_fa:.2f}x")
print(f"N×N矩阵大小: {H*N*N*2/1e9:.2f}GB")
```

（如无GPU，计算理论加速比：FA IO = 77MB，标准IO = 544MB，加速比 ≈ 7x）

---

## 完成检查
- [ ] 标准attention HBM读写量推导（三步逐步计算 + 数值代入）
- [ ] FA v1 IO复杂度完整推导（Bc/Br定义 + 分步推导 + 化简）
- [ ] Online Softmax合并公式推导（l_new和O rescale公式）
- [ ] 数值验证（x=[3,1,4,1,5,9,2,6]分两块合并）
- [ ] FA v1 vs v2伪代码对比（循环顺序 + 写回次数差异）
- [ ] FA技术演进时间线图
- [ ] （可选）代码实测或理论加速比计算
