## 直觉示例

四卡各保管一本书的四分之一。
要让第一页的问题查阅所有页，可以让问题留在原地并把各段资料依次传来；
也可以让每人负责一种查询头，把全书关于该头的资料先集中给他。
两种传输都能算出同一个注意力结果。

把一篇长文的首段和末段交给两张卡。
末段的词必须看到首段的键值，若每卡只在本地做因果注意力，越过分段边界的引用就全部断掉。
另一个直觉错误是先在每段做 softmax 再取均值；一个高度匹配的远端词可能应该拿到几乎全部质量，两段各占一半显然不对。
保持全局归一化才等价于一次完整注意力。

## 原理

### 问题根源与演进脉络

序列过长时，全局分数矩阵难以落入显存。
分块算法可消掉显式二次存储，却仍有线性增长的 Q、K、V 和平方级配对计算。
上下文并行让不同设备负责不同查询位置，或把布局转成每卡持有少数头的完整序列。
设计时区分训练、预填充与逐词解码，通信的张量形状及可遮蔽它的计算量差异很大。

环的逻辑顺序可以按物理拓扑排列，注意力的语义顺序则由全局位置决定。
前者允许改变，后者不能随 rank 重编号。
先用不能整齐分片的短文本加 padding 做全量对照，再检查环形缓冲循环使用后的结果。

### 核心机制逐层剖析

环上每次收到 K/V 后，用全局位置生成因果掩码，保留每行的最大分数、指数和、加权值之和。
合并新块时把旧分母与分子同时乘以指数尺度，再累加本块。
全遮蔽块的贡献取零，直接用负无穷减负无穷会产生 NaN。
Ulysses 则交换所有头块以获得局部完整的序列注意力。
前后两次转置需要互逆，尤其 GQA 中多个查询头共享同一 KV 头，须保证分组及布局没有被展平顺序打乱。

因果掩码下，序列前端可见位置更少。
将序列分为两倍于 rank 数的块，早块与对称的晚块配对，可改善每卡有效计算量。
维护原始全局位置才能正确掩码。
环上传递时用双缓冲让下一块传输与本块 [[flash-attention-kernels|分块注意力]] 重叠。

### 工程对比与选型权衡

|方案|本地计算视图|尺度限制与代价|核验与选择|
|---|---|---|---|
|Ring Attention|Q 段固定，接收下一个 K/V 块并在线合并|无需按头数整除，环越大轮次越多、块越小|用全局坐标核对每一块掩码|
|Ulysses|All-to-All 将序列分片转为头分片，本地看完整序列，再转回|均匀切头且不复制 KV 时，组大小须整除 Q 与 KV 头数|同时验证本地 Q 头和 KV 头分组|
|混合 USP|组内 Ulysses 分头，组间 Ring 传 KV|以头数和节点域选二维网格，分别安排两种通信|选择组内互联与跨组环顺序|
|镜像因果分片|早块与晚块配给同一设备|保留全局位置，改善有效计算量的均衡|长短镜像配对平衡因果工作|

## 公式

设单样本序列长 $S$、环大小 $P$、KV 头数 $h_k$、头宽 $d$、每元素 $b$ 字节。
不跳过遮蔽传输的朴素环前向每卡发送
$$
V_R=(P-1)\frac{2S h_kdb}{P}.
$$
Ulysses 两次转置分别携带 QKV 与输出；均匀无复制时每卡的远端发送为 $V_U=(1-1/P)S(2h_q+2h_k)db/P$。
反向另计。
$h_q=32,h_k=8$ 时，朴素 Ulysses 可取 8 卡组；若有 32 卡，可用 $8\times4$ 的 Ulysses × Ring。
Ring 可跨越 8 卡限制，最终仍受可切位置数、消息延迟及块算力限制。

若每卡有 n 个查询、每块有 n 个键，单头一次 QK 和 PV 约需 4n²d 次浮点运算，K/V 消息为 2ndb 字节。
取有效算力 F 与带宽 B，忽略启动且密集非因果时要求 n 至少约为 bF/(2B) 才可能遮住发送。
因果跳块、GQA 和内核利用率都要另算。

## 实现

```python
import torch

torch.manual_seed(7)
q, k, v = torch.randn(3, 8, 4)  # 三组 [S,D]
pos = torch.arange(8)
scores = q @ k.T / 2
allowed = pos[None, :] <= pos[:, None]
reference = scores.masked_fill(~allowed, -torch.inf).softmax(-1) @ v
# 第二个 rank 的查询先处理全局较早的 KV 块
for rows in (pos[:4], pos[4:]):
    maximum = torch.full((4, 1), -torch.inf)
    mass = torch.zeros(4, 1)
    numerator = torch.zeros(4, 4)
    for cols in (pos[:4], pos[4:]):
        part = q[rows] @ k[cols].T / 2
        visible = cols[None, :] <= rows[:, None]
        part = part.masked_fill(~visible, -torch.inf)
        next_max = torch.maximum(maximum, part.amax(1, keepdim=True))
        # 全遮蔽行用零作临时参考，分子与分母贡献仍为零
        safe = torch.where(next_max.isfinite(), next_max, 0.)
        scale = (maximum - safe).exp()
        weights = (part - safe).exp()
        numerator = scale * numerator + weights @ v[cols]
        mass = scale * mass + weights.sum(1, keepdim=True)
        maximum = next_max
    result = numerator / mass
    torch.testing.assert_close(result, reference[rows])
    assert (mass > 0).all()
    assert result.shape == (4, 4)
print(reference.shape)
```

- 用远端块现成的事件交接缓冲，重叠发送和本轮计算。
- 双缓冲在反向还需保存或重算正确的在线统计。
- 扫不同序长与头组，分别报每卡峰值、每步时间及因果有效配对率。

## 近期模型

[[2310.01889|Ring Attention]] 与 [DeepSpeed Ulysses](https://arxiv.org/pdf/2309.14509) 提供两种不同的长序列分工。
比较 Llama 3.1、Qwen 长上下文变体、[[2412.19437|DeepSeek-V3]] 时，应分别读取训练阶段的长度、推理支持上限和并行实现。
128K 与 1M 是预算量级，窗口标称值不能证明训练采用 Ring 或 Ulysses。
Megatron SP 的逐位置节省另见 [[megatron-tp-sp|TP/SP]]。
[Llama 3](https://arxiv.org/abs/2407.21783) · [Qwen2.5-1M](https://arxiv.org/abs/2501.15383)

在 [[flash-attention-kernels|片上注意力]] 外围加入跨卡交换时，区分单卡显存下降和全组工作量。
百万位置的支持规格只说明接口或训练设定的一部分，定位选择算法要找训练并行配置与张量形状。

## 常见误解

- **误区：每段本地归一化后取平均即可。**　**回答要点：**块内先归一化再平均，不能代替利用块最大值与分母的精确合并。用一段 logits 全大于另一段的反例检查合并。
- **误区：Ring 完全没有规模上限。**　**回答要点：**Ring 不按头数切分，过小的本地块仍可能让通信无法被计算覆盖。把每轮传输、启动开销和最小可用块长写入预算。
- **误区：Ulysses 可以任意切头。**　**回答要点：**GQA 的均匀头分片度受 KV 头数约束；复制 KV 可放宽约束，但要重算流量。检查 Q、KV 头整除与复制后的字节数。
- **误区：打乱位置可直接均衡因果负载。**　**回答要点：**因果负载均衡须保留全局位置，不能把本地拼接顺序当作文本顺序。恢复全局位置再施加掩码与旋转编码。
- **误区：分块消掉了平方计算。**　**回答要点：**分别写出不物化的分数元素和仍然执行的乘加。
