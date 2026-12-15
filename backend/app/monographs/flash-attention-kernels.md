## 直觉示例

序列翻倍，注意力分数表的格子变成四倍。
下游只需要每行的加权结果，整张表写回 HBM 再读一遍是可以省去的。
[[2205.14135|FlashAttention 原论文]] 把这个问题化为分块归并。

假设查询只有一行，
历史有 8192 行，按每段 1024 个键分给八组。
各组都能算一个局部输出，
但只有携带该段的指数质量，最后合并时才知道哪段应占绝大部分权重。
等权平均会静默改变答案。
反过来若有数千个独立查询，
本来就有足够工作填满设备，再分段也许只增添中间写入和一次同步。

## 原理

### 问题根源与演进脉络

朴素注意力的分数与概率都可能按 [B,H,Sq,Sk] 落在 HBM，
尽管最终消费者只要 [B,H,Sq,Dv]。
对于长提示，平方中间量的读写远超所需保留的行摘要。
FlashAttention 将局部矩乘、掩码、在线归一化和值乘法放在同一分块流程，片上只短暂存在一小块分数。
反向重新生成局部概率，在高算力与有限带宽的条件下，增加算术反而可能节省时间。

FA2 改善查询并行及跨 warp 交换；FA3 还让供数与异步矩乘重叠。
这些优化依赖设备和工作负载。

### 核心机制逐层剖析

一次块计算让 Q 行保持驻留，反复加载 K/V 段，或按具体循环顺序交换两者的角色。
对每行维护最大值、分母和加权累加器；有因果边界的块只算可见位置，完全不可见块可跳过。
分头解码时 Q 维不足，拆分 KV 轴后，每个段返回局部输出与 log-sum-exp，最终归约以整行质量作权。
流水搬运可减少等待，却竞争寄存器和共享内存容量；超长行不等于任意分块都能达到理想重叠。

拆历史可补充并行度，但多段归约有开销。

### 工程对比与选型权衡

|内核|并行切分|减少的开销与代价| 选型时的核对项 |
|---|---|---| --- |
|FA1|Q/K/V 分块进入 SRAM|用在线 Softmax 归并；反向重算局部分数| 关心大中间量的 HBM 往返 |
|FA2|沿 Q 块并行 thread block，warp 各管不同 Q 行|减少非矩阵 FLOPs 与 warp 间共享内存交换| 多查询并行且头宽与内核相容 |
|FA3|Hopper producer/consumer warp group|TMA 搬运与 WGMMA 异步矩乘重叠；FP8 分块缩放与非相干变换抑制离群值误差| 先确认 Hopper 指令与数据格式 |
|Flash-Decoding|一个短 Q 并行处理不同 KV 段|多占用 SM，额外写部分结果并做最终归约| 长历史、小查询批量时比较段数 |
|FlashMLA|面向潜空间 KV 布局的解码内核|按 MLA 吸收形式读取压缩缓存，需匹配头维和硬件| 确认缓存形状和硬件后端 |

对应推导见 [[softmax-concept|在线归并]] 与 [[attention-evolution|MLA]]。

## 公式

对每段保存对数归一化常数 $L_j$ 与已归一化输出 $o_j$：

$$
L=\log\sum_j e^{L_j},\qquad o=\sum_j e^{L_j-L}o_j .
$$

若两段指数质量为 2、3，局部标量输出为 4、9，总输出为 $(2\times4+3\times9)/5=7$。
直接平均得到 6.5，忽略了片段质量。
长 8192 的一张稠密 FP16 分数矩阵占 128 MiB/头；分块消去该 HBM 中间量，全注意力的点积数仍随长度平方增长。

令 $L_j=\log\sum_{i\in j}\exp s_i$，$o_j$ 是段内归一化后对值的加权和。
先从共同最大 $m$ 得 $L=m+\log\sum_j\exp(L_j-m)$，
于是每段的全局质量份额为 $\exp(L_j-L)$，总和为一。
空段的质量为零，不应把 NaN 局部结果与零相乘。
为反向保存归一化常数和最终输出后，可在局部重构概率块；dropout 开启时还须恢复一致的随机掩码。

## 实现

```python
import torch
def merge_splits(log_mass, partial):
    # [splits, heads] 与 [splits, heads, dim]；至少一段有有效键
    weights = torch.softmax(log_mass.float(), dim=0)
    return (weights[..., None] * partial.float()).sum(dim=0)

def split_attention(q, k, v, lengths):
    # q:[H,D]；k、v:[S,H,D]
    offset = 0
    masses, outputs = [], []
    for step in lengths:
        keys = k[offset:offset+step]
        values = v[offset:offset+step]
        offset += step
        if step == 0:
            masses.append(q.new_full((q.size(0),), -torch.inf))
            outputs.append(torch.zeros_like(q))
            continue
        s = torch.einsum("hd,shd->hs", q, keys) / q.shape[-1]**0.5
        masses.append(s.logsumexp(dim=-1))
        outputs.append(torch.einsum("hs,shd->hd", s.softmax(-1), values))
    assert offset == k.shape[0] and offset > 0
    return merge_splits(torch.stack(masses), torch.stack(outputs))


torch.manual_seed(13)
q = torch.randn(3, 8)
k, v = torch.randn(2, 17, 3, 8)
full = split_attention(q, k, v, [17])
for lengths in ([1, 16], [4, 0, 6, 7], [1] * 17):
    torch.testing.assert_close(split_attention(q, k, v, lengths), full)
print(full.shape)
```

- 全局块大小要与头维、因果边界和片上容量配合；分别测满块、尾块和全空段。
- 保留 log-sum-exp 的累加精度，比较不同分段数的行输出与反向梯度。
- 用时间线区分局部 kernel、段间归约和等待，观察拆分是否真正提高设备占用。

## 近期模型

FA3 的 Hopper 生产与消费 warp 协作隐藏搬运延迟，FP8 路径需审核误差。
FlashMLA 使用潜缓存的特定布局。
[FA3](https://arxiv.org/abs/2407.08608) · [FlashMLA](https://github.com/deepseek-ai/FlashMLA)

[[2310.01889|Ring Attention]] 把同一行的键值段分布到邻居设备，重叠条件还取决于互联。[[2405.04434|V2 的 MLA]] 在解码时用潜空间改变输入宽度，布局不兼容时即使使用通用 FlashAttention 也可能先展开键值。[[inference-engines|推理引擎]] 的端到端曲线还包含调度、块表和排队，应把首轮预填充、逐步生成与整套服务分别报告。

## 常见误解

- **误区：精确注意力应逐比特相同。**　**回答要点：**写出可容忍误差并单测极端 logits，先区分数值顺序和掩码语义。
- **误区：换二代内核就没有标量工作。**　**回答要点：**FA2 仍需指数与归约，减少的是部分非矩阵运算。逐行最大值与分母必须计算，只是分摊、布局和中间更新得以改进。
- **误区：分段结果可以简单平均。**　**回答要点：**Split-K 需要以 log-sum-exp 合并局部结果。构造一段含极大分数的反例，比较按质量归并与算术平均。
- **误区：FlashMLA 会自动给普通模型压缩 KV。**　**回答要点：**MLA 的投影吸收来自模型代数，内核负责高效执行该形式。模型必须提供兼容的潜表示，融合内核不负责重新训练权重。
- **误区：解码拆的段越多就越快。**　**回答要点：**工作变细会增加归约与同步，需扫描不同段数并按批量和长度分桶。
