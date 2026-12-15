## 直觉示例

把 FFN 扩张层的输出通道均分给四卡，GeLU 可以在每卡独立完成。
降维层若沿相同的中间通道分行，各卡只得到对输出的部分贡献。
直到残差相加前才必须凑齐这个和。
下一层的 LayerNorm 又只需要同一个位置的完整隐藏向量，结果可以按位置交还各卡。

假设两张卡各拿到同一批词的隐藏表示，第一层投影各负责一半输出通道。
中间激活就在本地做非线性；第二层各卡只算部分和，只有这一步需要交换结果。
若把非线性放在未归约的加法两侧，数值会变，因为 GeLU 作用在两个部分和上再相加通常不等于作用在总和上。
矩阵切在哪一维，决定通信能否搬过算子。

## 原理

### 问题根源与演进脉络

张量并行针对单层过大的矩阵。
矩阵乘法对内维的贡献可加，某些逐通道非线性却不可交换，于是连续两层要配对切分。
注意力按头拆分允许本地算 softmax，输出投影再归约。
层间残差、归一化和 Dropout 等逐位置算子若在 TP 组上复制，
长序列时会留下显著的激活副本；SP 正是利用这些算子的独立位置重排通信边界。

列切分下各卡的本地输入梯度只是局部贡献，反向需要求和；行切分输出在前向求和后，各卡反向读取相同的上游梯度。
若将普通通信调用包成没有正确反向映射的算子，即便前向值相同，也可能训练出错误参数。

### 核心机制逐层剖析

取序列优先的 [S,B,H]，列切分沿中间宽度产生 [S,B,F/T]，行切分对每个 rank 的局部乘积求和。
在输出边界用 ReduceScatter 同时求和并让各卡只保留 S/T 个词，
逐词归一化能本地完成；下一个矩阵层需要所有位置时再 AllGather。
两步传输量在理想环上等于一次 AllReduce，但它们之间存在依赖，真实耗时会随调度变化。
残差必须切成相同的词段，Dropout 的随机流也要与重算匹配。

注意力可按头切 QKV、按行切输出投影。
GQA 还需检查 KV 头能否整除。
计算量大时，分块启动 AllGather 与 GEMM 可重叠；
若当前乘法需要所有块同时就绪，单纯设置异步标志没有可消费的中间结果。
反向 dgrad 的 collective 也可与权重梯度 GEMM 重叠。

### 工程对比与选型权衡

|边界|本地数据与计算|collective|核验与选择|
|---|---|---|---|
|ColumnParallelLinear|共享输入，按输出通道切权重|前向局部，反向求和输入梯度|检查每片的输出通道布局|
|GeLU / SwiGLU|按通道非线性；门控与值配对分片|本地|两个门控分支要选相同通道|
|RowParallelLinear|按输入通道切权重，输出部分和|经典前向 AllReduce|行切分的偏置只加一次|
|SP 的残差、Norm、Dropout|划分序列位置，各位置持有完整隐藏维|行并行出口 RS，下个列并行入口 AG|检查残差和归一化所在的序列片段|

## 公式

设微批 $B$、序列 $S$、隐藏维 $H$、每元素 $b$ 字节，$M=BSHb$，TP 度为 $T$。
对一个原先每卡复制的逐位置激活，SP 每卡保存 $M/T$，节省 $M(1-1/T)$。
注意力和 FFN 内部及临时 gather 缓冲须另计。
$$
V_{\rm RS}=V_{\rm AG}=\frac{T-1}{T}M,\qquad
V_{\rm RS}+V_{\rm AG}=V_{\rm AR}.
$$
同一形状在经典块前向两处归约，每卡发 $4(T-1)M/T$ 字节；反向等形状再付一遍。
$T=4$、$M=64$ MiB，单处 RS 与 AG 各发 48 MiB，依赖等待时间可以不同。

若 S=2048、B=1、H=4096，BF16 激活为 16 MiB，八路 SP 在切分边界每卡保留 2 MiB。
一轮环形归约每卡发送 28 MiB；拆为两阶段各发送 14 MiB。
这个等量关系限于该激活的通信，不能推出反向所有缓冲区也恰好缩小八倍。

## 实现

```python
import torch
from torch.nn import functional as F

torch.manual_seed(3)
ranks = 2
x = torch.randn(6, 4)  # [S,H]，省略批维
up = torch.randn(4, 8)
down = torch.randn(8, 4)
bias = torch.randn(4)
ref = F.gelu(x @ up) @ down + bias
columns = up.chunk(ranks, dim=1)
rows = down.chunk(ranks, dim=0)
partial = []
for col, row in zip(columns, rows):
    local = F.gelu(x @ col)
    partial.append(local @ row)

summed = torch.stack(partial).sum(0)
torch.testing.assert_close(summed + bias, ref)
segments = [p.chunk(ranks, dim=0) for p in partial]
sharded = []
for rank in range(ranks):
    owned = sum(p[rank] for p in segments) + bias
    sharded.append(F.layer_norm(owned, (4,)))
expected = F.layer_norm(ref, (4,))
torch.testing.assert_close(torch.cat(sharded), expected)
assert sharded[0].shape == (3, 4)
size = 2048 * 4096 * 2
assert 2 * 7 * size // 8 == 28 * 2**20
print(summed.shape, sharded[0].shape)
```

- 分片权重初始化与加载时核对通道的全局顺序。
- 给 Dropout 和重算分配可重现的随机数子序列。
- 测不同微批的通信覆盖率，检查输出偏置与残差只加入一次。

## 近期模型

[[1909.08053|Megatron-LM]] 的列行配对在 Megatron-Core 中可与 sequence parallel 组合。
八 GPU 高带宽节点上，TP 度取 2、4、8 可让逐层同步留在 NVLink 域；跨节点扩大 TP 后要重新测链路。
长序列注意力本身的工作集可另交给 [[context-parallelism-ring|上下文并行]]。
[Megatron-Core TP](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/tensor_parallel.html)

[[2412.19437|DeepSeek-V3]] 的专家通信与 TP 的逐层同步有不同所有者；把 [[zero-fsdp-sharding|FSDP 参数取回]] 也画到同一时间轴，才知道跨机流量来自哪一方。
Megatron-Core 的具体实现还应核对异步归约是否有足够大的 GEMM 可遮蔽。

## 常见误解

- **误区：两层矩阵可以随意切。**　**回答要点：**行并行结果是部分和，拼接不能代替求和。用非线性前后的数学表达检查可交换性。
- **误区：SP 消除了归约开销。**　**回答要点：**两种布局发送的理论字节相同，首包延迟和峰值缓冲可能不同。逐阶段核对发送字节与两次启动时间。
- **误区：所有激活都缩小 T 倍。**　**回答要点：**SP 切的是逐位置激活，LayerNorm 所需的完整隐藏向量仍在本地。标出切分与复制区间，以及前反向保存点。
- **误区：归约前各卡都加完整偏置。**　**回答要点：**复算偏置在求和后会被重复加几次。
- **误区：SP 能独立完成全局注意力。**　**回答要点：**TP 度 8 是特定节点布局的常见选择，跨机链路和实际矩阵形状才决定最佳取值。沿序列还原和头分片辨别 SP、TP 与 CP。
