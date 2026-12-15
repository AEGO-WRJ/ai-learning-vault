## 直觉示例

生成一个 token 时，每个权重只服务一行输入；把 64 个请求拼起来，同一次权重加载便能服务 64 行。
计算指令变多，搬运的权重却几乎一样。
诊断 [[kv-cache|Decode 瓶颈]] 可以从“每读一字节做多少乘加”开始。

设一层方阵宽 4096，半精度权重约 32 MiB。
只做单行输出，需要约三千三百万次浮点运算，相当于每读一个权重字节做一次运算。
批内有 128 行恰好复用同一权重时，强度可大幅上升。
但如果每行各自触发一次独立发射、权重也无法留在片上，模型名义上的大 batch 并不会自动得到这项复用。

## 原理

### 问题根源与演进脉络

模型参数能装入显存，只回答容量问题。
每个 token 仍要在限定时间内把字节送到执行单元。
标称 FLOPS 很高的硬件处理逐元素算子时可能一直在等待内存；反过来，小矩阵没分配足够并行工作时，带宽和算力都没有打满。
Roofline 首先给出两个上界，再让测量解释为什么实测点落在界内。

以 DRAM 为边界计数：中间结果落显存再读回，须计两向流量；留在片上则不能重复计费。
L2 与 DRAM 图的分母不同。

### 核心机制逐层剖析

以 [M,K] 乘 [K,N] 为例，一个 tile 的左输入可服务多个输出列，右输入可服务多个输出行，输出累加在寄存器中。
协作加载的地址是否连续影响事务利用率，等待上一轮搬运后再计算会使本来可重叠的两段串行。
双缓冲能提前加载下一块，却要占额外片上容量。
测算时同时观察实际矩阵形状、有效内存吞吐和 SM 上活跃协作组；只凭设备利用率一个百分数分不出算力饱和、访存等待或 CPU 供给不足。

一个 warp 的 32 条 lane 连续访问相邻元素时，内存事务能覆盖更多有效字节。
转置 tile 在共享内存中常沿列读；给行跨度加一个元素可改变 bank 映射。
对同一地址的广播与不同地址冲突需要分开统计。

融合残差与 RMSNorm 或融合注意力可让中间量留在片上，前提是寄存器压力没有造成 spill。

### 工程对比与选型权衡

|位置|可见范围与容量尺度|工程问题| 选型时的核对项 |
|---|---|---| --- |
|寄存器|线程私有，SM 分配|累加器复用；寄存器压力过高会 spill| 局部累加过多时看 spill 流量 |
|共享 SRAM|线程块协作，通常几十至数百 KiB/SM|按 tile 搬运；同 bank 不同地址易串行| 转置或矩阵 tile 看 bank 冲突 |
|L2|片上跨 SM 缓存，MiB 级|相邻块是否重用权重；命中率随工作集变化| 热权重若能复用，应单测冷热启动 |
|HBM|全局显存，GiB 级|合并事务，减少中间张量写回| 长 KV 扫描看实际 DRAM 字节 |

## 公式

$$
I=F/D,\qquad P_{\rm attainable}\le\min(P_{\rm peak},WI),\qquad I^*=P_{\rm peak}/W .
$$

用稠密 FP16 Tensor Core 峰值作上界，H100 SXM 约 $989/3.35=295$ FLOP/B，A100 80GB SXM 约 $312/2.039=153$ FLOP/B。
这里 TFLOP/s 与 TB/s 均用十进制，未计结构化稀疏倍增。
[H100 规格](https://www.nvidia.com/en-us/data-center/h100/) · [A100 规格](https://www.nvidia.com/en-us/data-center/a100/)

令 $K=N=4096$，计算 $[B,K][K,N]$，假设每个 FP16 元素只读写一次。
强度为 $2BKN/[2(KN+BK+BN)]$。
$B=1$ 时约 1 FLOP/B，$B=64$ 时约 62 FLOP/B。
合批使两者更接近拐点，但本例仍在两块卡的理想带宽斜线下。
缓存命中会改变 HBM 字节分母，应同时测量实际流量。

$F,D$ 为 FLOPs 和 DRAM 字节，$W$ 为带宽。
理想执行时间至少为 $\max(F/P_{\rm peak},D/W)$，若计算与搬运不能重叠，实际还会更慢。
计时前预热并区分冷热数据。

## 实现

```python
from dataclasses import dataclass


@dataclass
class Device:
    flop_s: float
    byte_s: float


def bounds(rows, inner, cols, device, element_bytes=2):
    # X [rows,inner] @ W [inner,cols] -> Y [rows,cols]
    flops = 2 * rows * inner * cols
    payload = element_bytes * (rows * inner + inner * cols + rows * cols)
    math_s = flops / device.flop_s
    memory_s = payload / device.byte_s
    return flops / payload, math_s, memory_s


h100 = Device(989e12, 3.35e12)
ridge = h100.flop_s / h100.byte_s
previous = 0
for rows in (1, 16, 128, 512, 2048):
    intensity, compute, transfer = bounds(rows, 4096, 4096, h100)
    lower_ms = max(compute, transfer) * 1000
    assert intensity > previous
    previous = intensity
    limiting = "compute" if compute >= transfer else "memory"
    print(rows, round(intensity, 2), limiting, lower_ms)

single, _, _ = bounds(1, 4096, 4096, h100)
large, _, _ = bounds(2048, 4096, 4096, h100)
assert single < ridge < large
```

- 先用设备实际支持的 dense 数据类型选峰值，结构化稀疏峰值只适用于匹配布局。
- 矩阵 tile 的大小改变寄存器与共享内存用量，用 profiler 检查驻留度和回写。
- 融合相邻点算子后重新测真实 DRAM 事务；把端到端时间与单算子上限分别报告。

## 近期模型

Hopper 以 TMA 异步搬 tile，用 WGMMA 让 warp group 发起矩阵计算。
Blackwell 的 FP4/FP8 Tensor Core 路径还需匹配量化布局与 scale。
Jetson AGX Orin 使用 LPDDR5，AGX Thor 使用 LPDDR5X；CPU、GPU 与其他设备竞争系统内存带宽。
边缘 [[ipc|共享内存]] 可以省去部分复制，无法消除推理对同一内存控制器的访问。
[Jetson 模组](https://developer.nvidia.com/embedded/jetson-modules)

[[2306.00978|AWQ]] 在小批解码减少权重流量，收益能否兑现还看解包是否与矩乘融合。[[2205.14135|FlashAttention]] 选择改变分数矩阵的生命周期，而没有减少精确注意力的配对数。拿 H100 的带宽图去估算 [[thor|Thor 六帧项目]] 时应重新测共享内存控制器上的竞争，不能把离散显卡的 HBM 假设照搬到统一 LPDDR。

## 常见误解

- **误区：低于峰值就是带宽瓶颈。**　**回答要点：**工作太少、形状错位或 CPU 未及时提交也会使两个指标都很低。
- **误区：共享内存无 bank 冲突就保证全局读连续。**　**回答要点：**画出线程束在两个存储层级上的地址，分别检查。
- **误区：融合两个算子一定提升速度。**　**回答要点：**检查寄存器压力、驻留块数以及融合前后实际读写。
- **误区：批量翻倍强度必然翻倍。**　**回答要点：**计算强度随批量和缓存命中而变，不能只按算子名归类。先确认权重只读一次，私有 KV、激活与输出流量不会按相同比例被共享。
- **误区：拿规格带宽除张量字节就是实测时延。**　**回答要点：**它只给可达到的理想界，还要记录真实读写、等待与调度。
