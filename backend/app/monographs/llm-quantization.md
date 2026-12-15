## 直觉示例

若每生成一个 token 都要读一遍 70B 权重，
把每个权重从 16 位打包成 4 位会缩短读数路径。
真正的热循环还要读取 scale、解包并乘上激活；[[gpu-memory-roofline|Roofline]] 可以判断这些动作是否值得。

一组 128 个权重原本都落在正负一之间，只有一个值等于十四。
若沿组取最大绝对值再除七，步长为二，许多对预测有用的小数会被舍成零。
把组切细通常能隔离离群值，但要额外保存更多尺度。
比较两种方案时既要核算字节，也要把误差乘上实际输入；落在高激活通道的同样舍入误差，可能更改最终选词。

## 原理

### 问题根源与演进脉络

小批解码为少数位置反复读权重，打包两个四位码能减轻读取压力。
通常在寄存器中解包、缩放并以较高精度累加；若先展开整张权重再写回显存，部分收益会消失。

误差来源可拆成裁剪和舍入。
窄范围让大值饱和却给密集区更多有效刻度，宽范围保住极端值却提高普通值误差。
校准应覆盖线上提示长度、语言和任务，分别看各通道饱和率及层输出偏差。
比较 GPTQ、AWQ 时应固定量化位数、组长与校准预算，再观察任务质量和实际分派到哪条内核。

### 核心机制逐层剖析

设线性层权重 [N,K]、输入 [M,K]。
沿 K 分组后尺度张量为 [N,ceil(K/G)]，核内按输出通道和输入块找到相应尺度。
量化输出误差满足 $\Delta Y=X\Delta W^\top$，某通道输入幅值会放大该列误差。
按输入通道做等价缩放时，权重与激活两侧必须互相抵消，常把逆尺度折进上一层。
残差或多支路共享输入时要核查所有消费者，否则浮点函数本身已经改变。
打包测试需要覆盖负码、边界码和奇数尾部。

对称量化的实数零映射到整数零，仿射表示另用零点。
按组定标缩小了离群值的影响范围。

GPTQ 利用二阶近似补偿误差。
E4M3 与 E5M2 分别偏向尾数精度和指数范围。

### 工程对比与选型权衡

|方法|量化对象|校准依据|硬件与常见工作区| 选型时的核对项 |
|---|---|---|---| --- |
|RTN|权重|直接按范围舍入|低成本基线，解码需打包内核| 先检查舍入噪声与饱和率 |
|GPTQ|权重|校准激活估算二阶误差，逐步补偿|W4A16，关注解包与形状| 校准分布与目标设备一致 |
|AWQ|权重|激活幅值揭示敏感通道，搜索等价缩放|权重只读路径，常用于小批量 decode| 验证敏感通道与真实内核 |
|SmoothQuant|权重与激活|校准后将激活离群幅值移向权重|W8A8 可走 INT8 GEMM，适合较大矩阵| 预填充的大矩阵和激活开销 |
|FP8 分块缩放|激活和/或权重|静态或运行时块统计|FP8 Tensor Core，prefill 需摊薄定标开销| 关注 FP8 支持与局部离群 |

## 公式

$$
q=\mathrm{clip}(\mathrm{round}(x/s)+z,q_{\min},q_{\max}),\qquad \hat{x}=s(q-z).
$$

以 700 亿参数、十进制 GB 估算：FP16 为 140 GB，打包 INT4 为 35 GB；每 128 个参数再存一个 FP16 scale，增加 $70\times10^9\times2/128=1.09375$ GB。
忽略零点、对齐及未量化层，在 2 TB/s 持续带宽下单次完整读权重的下界约 70 ms 与 18.05 ms。
该估算未计解包、计算、[[kv-cache|KV]] 和通信。

$s$ 为步长，$z$ 为零点。
无裁剪、最近邻舍入时，单权重误差不超过半个刻度。
层误差还乘输入；放大敏感通道可检验这一差异。
实际载荷须加入尺度、对齐及高精度残留。

## 实现

```python
import torch
def group_reference(weight, group=128):
    rows = weight.float().reshape(weight.shape[0], -1, group)
    scale = (rows.abs().amax(-1, keepdim=True) / 7).clamp_min(1e-12)
    codes = (rows / scale).round().clamp(-7, 7).to(torch.int8)
    return (codes * scale).reshape_as(weight)

torch.manual_seed(21)
weight = torch.randn(5, 32)  # [out,in]
weight[0, 3] = 14
x = torch.randn(8, 32)
rows = weight.reshape(5, 4, 8)
scales = rows.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
codes = (rows / scales).round().clamp(-7, 7).to(torch.int16)
unsigned = codes + 8
# 每个字节低位放偶数列，高位放奇数列
packed = (unsigned[..., ::2] | (unsigned[..., 1::2] << 4)).to(torch.uint8)
lo = (packed & 15).to(torch.int16) - 8
hi = (packed >> 4).to(torch.int16) - 8
decoded = torch.stack([lo, hi], dim=-1).flatten(-2)
assert torch.equal(decoded, codes)
restored = (decoded * scales).reshape_as(weight)
torch.testing.assert_close(restored, group_reference(weight, 8))
error = (restored - weight).abs().reshape_as(rows)
assert torch.all(error <= scales / 2 + 1e-6)
assert packed.numel() == weight.numel() // 2

y_fp = x @ weight.T
y_w4 = x @ restored.T
print(packed.numel(), scales.numel(), (y_fp - y_w4).abs().max().item())
```

- 将两个四位码和组尺度按内核期望顺序打包，尾组显式填充并屏蔽无效通道。
- 让解包与反量化接在矩乘入口，避免整张权重写回；核实 profiler 里实际 kernel。
- 对不同输入幅度分别记录裁剪、舍入、层误差与任务质量，使用相同数据作浮点参照。

## 近期模型

V3 以激活 $1\times128$ 组和权重 $128\times128$ 块做细粒度 FP8 训练；发布卡另列存储格式。
权重、累加、KV 精度应分别核对。
[[2412.19437|V3 技术报告]]

Blackwell NVFP4 和 Marlin 各有布局约束。
用 [[inference-engines|实际引擎]] 确认算子路径。

[[2306.00978|AWQ 精读]] 将敏感通道分析与 TinyChat 实际算子分开；近似误差降低不必然转化成速度。[[mixed-precision-fp8-training|FP8 训练]] 还要维护缩放与高精度更新状态，部署同一模型时完全可以采用其他缓存精度。[[kv-cache|长上下文缓存]] 的误差会在许多后续查询中被重复读取，需补充长距离任务回归。

## 常见误解

- **误区：W4A16 表示整个推理图每项都四位。**　**回答要点：**权重 4 位不代表激活、KV 与归约都用 4 位。逐项说明工作权重、输入激活、输出、累加寄存器与 KV 使用的格式。
- **误区：挑绝对值最大的权重保护就足够。**　**回答要点：**离群通道由激活与权重的相互作用决定，仅看权重直方图可能漏判。比较同等权重误差在不同输入通道上的输出响应。
- **误区：文件缩小四倍等于服务吞吐乘四。**　**回答要点：**存储压缩率不能直接乘到端到端吞吐上。统计解包、尺度、激活和历史 KV 的读写，再看本机工作负载。
- **误区：一份校准集适用于所有业务。**　**回答要点：**校准集长度、语言与任务分布会改变精度结论。用目标域数据单测文本、长文和稀有模式，防止平均困惑度掩盖回归。
- **误区：逐元素近似相等就保证贪心词一样。**　**回答要点：**前两名 logits 非常接近时微小偏差即可改变排名，并影响后续上下文。
