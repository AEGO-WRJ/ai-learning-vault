## 直觉示例

同一批样本送给四张卡：DP 让每张卡完整处理不同样本；TP 让四张卡共同算同一层矩阵的不同列；PP 把模型层分为四站，让微批依次流过。
遇到 MoE，EP 按路由把 token 送给专家；遇到超长文本，CP 把同一样本的位置分段存放。
选策略前先问，单卡装不下的是状态、激活，还是工作量。

有十六张卡，单层矩阵能放进一机，但整套优化器状态超出单卡容量。
直接开十六路 TP 会让每层收尾都跨机等待；若先按层或优化器所有权拆开，跨机通信可能只发生在层边界或一轮反向的桶边界。
把网络看成不同收费的边，再问“这个张量要在这里同步多少次”，比把卡数写成一个大乘法更容易定位瓶颈。

## 原理

### 问题根源与演进脉络

先区分样本副本、张量分片、层段、专家和上下文五个坐标。
同一 rank 可以属于多个通信组，但并非所有维度都彼此独立相乘，例如某些框架从数据并行域中再划出专家组。
逐层同步关系决定频率，权重、梯度和优化器所有者决定常驻字节；把这些坐标压缩成一个并行度，会把高频小消息当成低频大归约来估价。

实际规划可以反向从显存不足的时间点开始。
若峰值出现在权重收集期间，调流水微批未必解除约束；若峰值由跨层保存的激活组成，仅仅切开优化器也不一定足够。
先把每个时间区间的所有者和临时副本列成账。

### 核心机制逐层剖析

在一次微批前向中，列并行投影只产生本地特征，行并行输出部分和要先归约再进入残差。
若边界位于另一个流水段，再发送 [B,S,H] 激活；稀疏层还按专家重排同一组 token。
反向按相反方向交还激活梯度，数据并行归约必须等相应参数梯度就绪。
对每个张量标注何时产生、最后一次读和副本是否完整，再判断预取能提前多少，以及它与前一个微批重叠时是否会挤占显存。

### 工程对比与选型权衡

|策略|切分维度|通信原语|开销随什么增长|常用拓扑|训练与推理角色|
|---|---|---|---|---|---|
|DP / ZeRO|样本与模型状态|AllReduce、ReduceScatter、AllGather|梯度字节数、逐层取参次数|节点间 IB / RoCE；分片组也可放节点内|扩训练批量；推理副本分流请求|
|TP|层宽、注意力头|AllReduce 或成对的收集与散发|每层激活大小与同步延迟|优先节点内 NVLink|大层并行，可能降低单请求每步时间|
|PP|层深|点对点 send / recv|stage 边界激活与微批次数|跨节点 IB / RoCE，均衡各段|扩模型深度；生成需考虑流水空泡|
|EP|专家与路由 token|All-to-All|token 数、专家负载偏斜|高双向带宽、低拥塞交换网络|稀疏训练与 MoE 推理|
|CP|序列位置|环形点对点或 AllGather|序列长度与每段 KV|NVLink 或拓扑感知 IB 环|长序列训练与长提示词计算|

## 公式

设 $\Psi$ 为参数个数，$N_d$ 为 DP 组大小。
混合精度 Adam 的示例模型中，半精度参数和梯度各占 $2\Psi$ 字节，FP32 主权重与两份矩各占 $4\Psi$。
每卡常驻状态按字节估算如下，未计激活、临时收集缓冲与通信工作区。

$$
M_0=16\Psi,\quad M_1=(4+12/N_d)\Psi,\quad
M_2=(2+14/N_d)\Psi,\quad M_3=16\Psi/N_d .
$$

一次 TP 环形归约，$p$ 卡、每卡激活 $M$ 字节，每卡发送 $2(p-1)M/p$ 字节。

树形算法、SP 与融合算子的账目另算。

理想等时的 $p$ 个流水段处理 $m$ 个微批，非交错流水的空泡占比为 $\frac{p-1}{p-1+m}$。
增加微批数可以摊薄填充和排空时间，但微批过小会降低单次 GEMM 效率。

取总共十六个 rank，忽略 EP、CP，采用 TP=4、PP=2、DP=2。
每副本每微批四条样本，累计三次更新，整步有效批量等于 4×3×2=24。
TP 与 PP 合作处理同一条样本，不能再次乘入批量。
遇到不等长文本还应另报实际有效 token 总数。

## 实现

```python
from itertools import product

def mesh(dp, pp, tp):
    # [数据副本, 流水段, 张量分片] -> 全局 rank
    return {coord: rank for rank, coord in
            enumerate(product(range(dp), range(pp), range(tp)))}

def members(grid, coordinate, axis):
    ranks = []
    for other, rank in grid.items():
        if all(i == axis or a == b
               for i, (a, b) in enumerate(zip(coordinate, other))):
            ranks.append(rank)
    return ranks

grid = mesh(2, 2, 4)
coord = (0, 1, 2)
dp_group = members(grid, coord, 0)
pp_group = members(grid, coord, 1)
tp_group = members(grid, coord, 2)
assert dp_group == [6, 14]
assert pp_group == [2, 6]
assert tp_group == [4, 5, 6, 7]
assert len(grid) == 16
microbatch = 4
accumulation = 3
samples = microbatch * accumulation * len(dp_group)
assert samples == 24
assert set(pp_group) & set(tp_group) == {6}
print(dp_group, pp_group, tp_group, samples)
```

- 枚举每组成员，验证同一坐标只能属于一个分片。
- 把前后向各次集合通信与微批编号写入时间线。
- 在峰值显存之外记录最慢 rank 和有效 token 吞吐，避免平均数掩盖等待。

## 近期模型

[[1909.08053|Megatron-LM]] 的层内并行可与 DP、流水和上下文切分组合。
稠密模型常优先将高频 TP 放在节点内 NVLink 域；大规模 MoE 还须按路由统计 EP 的 All-to-All 热点。
DeepEP 的 dispatch/combine 与计算重叠取决于微批大小、链路和专家倾斜。
[DeepEP 实现](https://github.com/deepseek-ai/DeepEP)

128K 级上下文可用 Ring 分段交换 KV，也可用 Ulysses 的 All-to-All 转换序列与头布局。
选择时分别核算通信缓冲与 [[kv-cache|KV Cache]]；训练时的并行度不能直接搬到 [[inference-engines|vLLM 与 SGLang]] 的分离式服务，后者还需支付 prefill 到 decode 的 KV 传输。

结合 [[collective-comms-topology|集合通信]]、[[zero-fsdp-sharding|状态分片]]、[[megatron-tp-sp|TP/SP]]、[[pipeline-1f1b-dualpipe|流水]]、[[moe-ep-deepep|专家派发]]、[[context-parallelism-ring|上下文并行]] 与 [[mixed-precision-fp8-training|元素精度]] 分账。

## 常见误解

- **误区：卡数就是有效批量倍率。**　**回答要点：**只有 DP 组处理不同样本。分清独立样本与合作计算同一样本的组。
- **误区：TP 越大每步越快。**　**回答要点：**跨 IB 扩 TP 可能让逐层 collective 延迟吞掉 GEMM 节省的时间。先测激活大小下的集合通信，再选 TP 域。沿每个残差块计同步次数，找到跨机频繁短消息。
- **误区：流水每段层数相等就均衡。**　**回答要点：**比较最慢段的实测时长、激活与通信而非层数。
- **误区：EP 的卡均分专家就够。**　**回答要点：**统计同一步最忙专家或目的节点的负载。
- **误区：SP 和 CP 都切序列所以等价。**　**回答要点：**画出进入全局注意力前后的布局与归约轴。
