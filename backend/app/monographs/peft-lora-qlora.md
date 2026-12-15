## 直觉示例

同一基座要适应两个词表相近、输出格式不同的任务。
若只需改变少数特征组合，可以存两套小矩阵；切换任务时替换小矩阵即可。
若领域词义和格式一起改变，仅给 query 注入低秩更新可能缺少表达容量。

把一个 4096 维投影替换为冻结基座和秩 16 的增量。
训练开始时希望输出与原模型一致，又希望第一步确实能更新；若两个低秩因子都置零，前者满足了，后者却失败。
把矩阵梯度展开一遍，就能解释为何一个因子随机初始化而另一个置零。
部署两套适配器时，还要决定是合并出两份基座，还是在共享权重上按请求切换低秩分支。

## 原理

### 问题根源与演进脉络

低秩假设约束的是特定任务所需的权重变化。
原权重本身完全可能满秩。
冻结基座省下其参数梯度和优化器状态，输入激活仍需参与反向；长上下文时，激活可能继续主导峰值。
选秩和选目标模块是两个实验因素，固定总参数预算比较 Q/V 与覆盖全部投影的方案，
才能回答性能差异来自覆盖范围还是额外容量。

QLoRA 的双重量化针对量化尺度等元数据；分页优化器用于峰值管理，发生迁移会引入实际链路延迟。
对照相同秩时还应固定适配器覆盖模块与训练长度，并记录显存峰值发生在哪一步。

### 核心机制逐层剖析

对批量输入 [B,S,D]，低秩支路先从 D 压到 r，再投到输出维，能避免显式形成完整增量矩阵。
合并只在相同基座、方向、尺度与精度契约下等价；低比特权重先反量化再合并，重新量化可能引入新误差。
多租户时保存基座指纹与适配器版本，混合批可按适配器分组。
训练时的分支 dropout 在推理应关闭，再比较合并前后的 logits；否则随机差异会被误诊为公式错误。

QLoRA 用适合近似正态权重的 NormalFloat 码本，
按块存尺度；double quantization 再编码这些尺度。
Paged Optimizer 利用统一内存管理优化器状态峰值，页迁移可能占用链路。
量化基座不接收权重更新，反向仍需经过其线性映射传播激活梯度。

### 工程对比与选型权衡

|家族|训练对象|推理与工程取舍|核验与选择|
|---|---|---|---|
|Addition|Adapter 瓶颈、Prefix|新计算路径或额外前缀占用上下文与 KV|核对新增前缀长度及额外算子|
|Selection|BitFit 只解冻偏置|参数少；无偏置模型须先检查可选参数|检查模型是否有偏置可选|
|LoRA|冻结原线性权重，训练低秩增量|静态稠密部署可预合并，去掉额外算子|按输入输出维度逐层计数|
|QLoRA|NF4 冻结基座与浮点 LoRA|低比特存储，通常反量化后以 BF16 计算|记录存储与计算精度及峰值|
|DoRA|权重幅值和方向分别适配|用 LoRA 适配方向，同时学习输出通道幅值|检查幅值归一化轴与代价|

## 公式

若 $W_0$ 为 $d_o\times d_i$，取 $A\in\mathbb R^{r\times d_i}, B\in\mathbb R^{d_o\times r}$，则
$$
W=W_0+\frac{\alpha}{r}BA,\qquad P_{\rm train}=r(d_i+d_o).
$$
方阵 $d=4096,r=16$ 时新增 131072 个参数。
GQA 的 K/V 投影可能为矩形，MLP 的 gate/up/down 同理，须逐层相加。
随机高斯初始化 $A$、令 $B=0$，初始函数等于基座；首步 $B$ 可收到梯度，$A$ 的梯度初始为零。
DoRA 可写作 $w_j=m_j v_j/\|v_j\|_2$，逐输出通道对方向归一化。

若同一方阵线性层用 BF16 保存两个低秩因子，新增 131072 个参数占 256 KiB；
对应冻结的 4096 方阵 BF16 权重占 32 MiB。
仅计这一层的可训练比例是 1/128，若同时选 Q、V 则预算分别相加，
不能把这个局部比例叫作整模型可训练比例。

## 实现

```python
import torch
from torch.nn import functional as F

torch.manual_seed(11)
din, dout, rank = 8, 6, 2
base = torch.randn(dout, din)
a = torch.randn(rank, din, requires_grad=True)
b = torch.zeros(dout, rank, requires_grad=True)
x = torch.randn(3, 4, din)  # [B,S,D]
scale = 4 / rank

def adapted(x):
    low = F.linear(x, a)
    return F.linear(x, base) + scale * F.linear(low, b)

initial = adapted(x)
torch.testing.assert_close(initial, F.linear(x, base))
initial.square().mean().backward()
assert a.grad.count_nonzero() == 0
assert b.grad.norm() > 0
with torch.no_grad():
    b.add_(b.grad, alpha=-.01)
    merged = base + scale * (b @ a)
    torch.testing.assert_close(adapted(x), F.linear(x, merged))
    assert b.numel() + a.numel() == rank * (din+dout)

# 两种适配器共用基座时只切换各自因子
other = torch.zeros_like(b)
second = F.linear(x, base) + scale * F.linear(F.linear(x, a), other)
torch.testing.assert_close(second, initial)
print(merged.shape, b.grad.norm().item())
```

- 训练前打印目标矩阵形状与总可训练参数。
- 以关闭 dropout 的参考前向验证合并，再单测量化回写。
- 对多租户批记录适配器标识，在切换时隔离对应状态。

## 近期模型

以 [[2106.09685|LoRA 第 4 与 7 节]] 的权重选择和秩实验为起点，固定训练 token、学习率和可训练参数预算，对比 Q/V、QKV/O、再扩展到 MLP 的配置。
对大模型先用 [[zero-fsdp-sharding|状态账本]] 区分权重、梯度、优化器与激活，测量实际峰值。
[[post-training-sft-rl|后训练全景]] 中的 SFT 或偏好优化都可采用这种参数化。
[QLoRA](https://arxiv.org/abs/2305.14314) · [DoRA](https://arxiv.org/abs/2402.09353)

对 Qwen 或 Llama 的 GQA 检查点，
K/V 宽度可小于 Q；MoE 检查点还可能有许多未激活专家。
沿具体模块树列目标矩阵再设计热切换，不能从家族名推断某层可用的秩或融合内核。

## 常见误解

- **误区：LoRA 假设原权重低秩。**　**回答要点：**秩控制单层增量容量，选择哪些投影同样会改变效果与参数量。指出低秩约束作用于增量；用两个满秩矩阵之差举例。
- **误区：所有因子从零开始最稳定。**　**回答要点：**两个因子都置零会让乘积的一阶梯度同时为零。分别推导 A、B 初始梯度，检查首步是否有信号。
- **误区：冻结权重后不需反向激活。**　**回答要点：**冻结参数只关闭其梯度，输入仍要传梯度。
- **误区：QLoRA 全程四位算术。**　**回答要点：**4-bit 指冻结基座的存储；激活、适配器和优化器状态各有精度。单列基座存储、矩阵乘法及优化器状态类型。
- **误区：任何适配器都能无损合并。**　**回答要点：**可合并线性增量能去掉额外前向算子，端到端时延仍由部署形状与内核决定。核对基座、转置、缩放和重新量化的误差。
