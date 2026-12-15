## 直觉示例

把 80 层网络的学习分支临时设为零。
Pre-Norm 把输入原样交给下一层，反向也有一条恒等路径；Post-Norm 仍要经过 80 次归一化的雅可比。
打开学习分支，观察每层残差范数与梯度范数，比只看最后的 loss 更容易定位不稳定。

取一个向量四项全等于 10。
减去均值后它只剩零，按均方根缩放却接近全一。
若把训练好的 LayerNorm 权重直接装入 RMSNorm，两者即使输出形状相同，也会给下游线性层截然不同的输入。
在深层堆叠里应同时看残差、支路写回量和二者夹角；支路均方根很小，层层同向写回仍可能积累成显著偏移。

## 原理

### 问题根源与演进脉络

自注意力搬运不同位置的信息，前馈层负责在单个位置组合和选择特征。
若每加一层都直接覆盖原表示，反向信号要连乘每层局部导数；残差提供较短路径，归一化则约束进入学习支路的数值尺度。
两种放置次序改变了恒等路径是否经过统计量。
原始翻译模型的训练设置与现代深解码器不同，不能只调换两个模块顺序而沿用所有超参。

若整行通道相等，方差为零，小常量将决定导数。
半精度先平方再转 FP32，溢出可能已经发生。
分别记录输入峰值、归约精度和输出尺度。

### 核心机制逐层剖析

把残差看作 [B,S,D] 的连续行，每行沿最后一维计算统计，批和序列之间不交换信息。
均方根归约需要整个隐藏维，与按 batch 求统计的 BatchNorm 有不同同步边界。
门控与上行投影将同一行各映为 H 个中间特征；一个支路经 SiLU 后逐项调制另一个，下行把结果投回 D。
若做列并行，可让相同中间通道对落在同一设备，门控乘法本地完成，下行部分和再归约。
倒置切分方向会在非线性之前增加通信。
复现一个块应从冻结随机种子的单层前向开始，分别比较梯度和残差相加的位置。

LayerNorm 同时去均值与缩放，RMSNorm 只控制均方根。
归约是否融合决定了真实 HBM 往返次数。

### 工程对比与选型权衡

|结构|一次子层的输出|诊断重点| 选型时的核对项 |
|---|---|---| --- |
|Post-Norm|$\mathrm{Norm}(x+F(x))$|梯度经过归一化，初始化与学习率预热敏感| 适合复现原始检查点；注意深层预热 |
|Pre-Norm|$x+F(\mathrm{Norm}(x))$|保留恒等梯度，残差流的幅值仍会增长| 适合深解码器；检查末端归一化 |
|Sandwich|残差支路输入及输出均归一化|分别控制送入子层与写回残差的尺度| 读配置区分支路归一化与残差归一化 |
|QK-Norm|对每头 Q、K 归一化后再求分数|控制 logits 尺度；位置旋转与可学习尺度需按实现核查| 比较每头尺度与 softmax 饱和程度 |

## 公式

$$
y_i=g_i x_i/\sqrt{d^{-1}\sum_j x_j^2+\epsilon},\qquad
F(x)=(\mathrm{SiLU}(xW_g)\odot xW_u)W_d .
$$
宽度 $4d$ 的常规两矩阵 FFN 有 $8d^2$ 个权重。
门控 FFN 有 $3dh$ 个，等参数得到 $h=8d/3$。
例如 $d=3072$ 时 $h=8192$，两者各有 75,497,472 个权重。
实际配置常为张量并行与对齐向上取整。

式中 $x_i$ 是一行第 $i$ 个通道，$g_i$ 为可学习增益，$\epsilon$ 防止零分母。
三矩阵的形状分别是 $d\times h,d\times h,h\times d$；先计权重再乘每次矩乘的乘加成本。
等参数不意味着等访存：两份门控中间量若都写回，再读回来相乘，会比就地融合多走一次大张量。
取一行 $(3,4)$、增益为一且忽略微小常数，均方根为 $\sqrt{12.5}$，归一化后两项平方的均值恰为一。

## 实现

```python
import torch
from torch.nn import functional as F

def gated_branch(x, gain, w_gate, w_up, w_down, eps=1e-6):
    xf = x.float()
    z = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * gain).to(x.dtype)
    return x + (F.silu(z @ w_gate) * (z @ w_up)) @ w_down

def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


torch.manual_seed(12)
batch, length, width, hidden = 2, 3, 6, 16
x = torch.randn(batch, length, width, requires_grad=True)
gain = torch.ones(width)
gate = torch.randn(width, hidden) / width**0.5
up = torch.randn_like(gate) / width**0.5
down = torch.randn(hidden, width) / hidden**0.5

# [B,S,D] -> 两条 [B,S,H] 支路 -> [B,S,D]
y = gated_branch(x, gain, gate, up, down)
ref = x + (F.silu(rms(x) @ gate) * (rms(x) @ up)) @ down
torch.testing.assert_close(y, ref)
assert gate.numel() + up.numel() + down.numel() == 8 * width**2

# 令写回为零，隔离残差的恒等梯度
identity = gated_branch(x, gain, gate, up, torch.zeros_like(down))
identity.sum().backward()
torch.testing.assert_close(identity, x)
torch.testing.assert_close(x.grad, torch.ones_like(x))
print(y.shape, x.grad.norm().item())
```

- 先转 FP32 再平方归约；输出可按激活类型写回，单独检查接近零和很大输入。
- 把两条上投影拼成一次 GEMM，保留正确的 gate/up 排列再做融合乘法。
- 沿隐藏维用 warp 归约，跨 warp 再同步；维度太大时需检查寄存器溢出是否抵消融合收益。

## 近期模型

Llama 3、Qwen2.5 与 DeepSeek-V3 的骨架普遍使用 RMSNorm 和门控 FFN，MoE 版本会替换部分 FFN。
Gemma 2 在子层两端设置归一化，Gemma 3 还对 Q/K 做归一化。
不能仅凭一个 RMSNorm 类名断定它位于残差的哪一侧。
[Gemma 2](https://arxiv.org/abs/2408.00118) · [Gemma 3](https://arxiv.org/abs/2503.19786)

[[1706.03762|原始 Transformer]] 的残差连线标明 Post-Norm。
[[2412.19437|V3]] 的稀疏前馈要等待专家合并再写回。
Qwen3 的头内归一化则控制注意力分数；沿 [[attention-evolution|分组注意力]] 分辨头宽与残差宽。
要评价性能，分别测两个投影、归约及写回。

## 常见误解

- **误区：有恒等路径就能任意增加层数。**　**回答要点：**画出支路雅可比与恒等项的和，再看深层残差尺度、学习率与梯度裁剪。
- **误区：归一化输出的均值一定为零。**　**回答要点：**RMSNorm 不减均值，输出的均值可以明显偏离零。用常量行分别计算两种归一化，检查是否包含去中心和可学习偏置。
- **误区：同宽门控层与 ReLU 层参数一样。**　**回答要点：**SwiGLU 有三块权重；比较参数量时必须调整中间宽度。分别列出上下投影和额外门控投影的形状，再核对硬件对齐取整。
- **误区：层里出现 Norm 就是 Pre-Norm。**　**回答要点：**QK-Norm 作用在注意力头内，不能替代整个残差流的归一化。沿残差边画实际拓扑，并注明统计沿整个隐藏维还是单头通道。
- **误区：融合一定减少一次通信。**　**回答要点：**同卡融合减少读写，跨卡部分和是否需要归约由分片轴决定。用一次前反向分别检查这两项。
