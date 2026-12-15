## 直觉示例

查收据有两种办法：保留每张原件并按问题检索，或不断把收据累加到固定大小的账本。
前者占用随时间增长；后者能快速回答总额，未必能还原第 871 张收据上的编号。
混合网络让许多层更新账本，间隔几层再检索原件。

设键只有两个正交方向。
先把红色写入第一个方向，再把蓝色写入第二个方向，沿各自方向查询可以分别还原。
若第二次写入的键几乎平行于第一把键，更新也会改变第一次的读数。
固定大小的状态能处理很长的流，却需要在有限表示中安排干扰、遗忘与覆写；在任务里加入近似键比单纯拉长上下文更能暴露这个问题。

## 原理

### 问题根源与演进脉络

全注意力保存逐位置记录，查询到达后才决定如何给整段历史分权重。
想把内存改成固定大小，就必须在看到未来查询之前先汇总过去。
核化注意力选择一种可分解相似度，让键特征和值的外积先相加。
线性化改变了能精确表达的权重族；不能因为矩阵乘法满足结合律就越过中间的指数归一化。

只累加会反复强化旧方向。
衰减控制记忆时长，门控决定写入量，Delta 规则按旧读数纠错。
穿插全注意力让部分层能直接寻址历史。

### 核心机制逐层剖析

对每个请求、每个状态头，保存 [Dk,Dv] 的矩阵。
每步先做衰减，用单位键从矩阵中读出旧关联，再外积写入误差。
查询乘更新后的矩阵得到当前输出。
训练要处理一整个 [B,S,H,D] 张量，逐位置 Python 循环会产生串行等待；可在块内利用矩阵操作，块间传递必要摘要。
在线服务则要把每个请求的状态与调度槽绑定，取消和抢占要保存同一步的各层状态。
仅恢复全注意力层的 KV 会让混合模型从两份不同前缀继续。

核化相似度可先累计键特征与值的外积，再用查询读取。
精确 softmax 无此结合律。
全注意力层仍保留 [[kv-cache|逐词 KV]]。

### 工程对比与选型权衡

|机制|跨步保留的对象|主要限制| 选型时的核对项 |
|---|---|---| --- |
|全 softmax|逐位置 K/V|prefill 的点积数随长度平方增长| 证据需要精确寻址，显存充足 |
|核化线性注意力|特征外积和与归一化状态|有限特征维造成关联干扰| 相似度核和归一化可匹配任务 |
|RetNet / RWKV|衰减的多尺度或加权状态|遗忘率影响可检索跨度| 需要不同时间尺度的记忆 |
|Mamba / 选择性 SSM|由输入调制的状态转移|递推与并行扫描需分别优化| 硬件有合适的 scan 内核 |
|Gated DeltaNet|带遗忘与纠错写入的关联矩阵|状态更新有带宽成本| 重复写入的关联检索任务 |
|SWA|固定滑窗内的显式 KV|窗外位置须间接传递| 局部原始上下文最重要 |

## 公式

令键归一化，单头状态 $S\in\mathbb R^{d_k\times d_v}$：
$$
U_t=\alpha_t S_{t-1},\quad S_t=U_t+\beta_t k_t(v_t-U_t^\top k_t)^\top,\quad o_t=S_t^\top q_t .
$$
若 $\alpha=\beta=1$ 且两次写相同单位键，第二次覆盖该键所读出的旧值。
头维 128、状态 FP32 时一个矩阵占 64 KiB；全注意力在 8192 个位置保留一对 FP16 的 128 维 K/V 约为 4 MiB。
这里按单头、单层、单请求计算。

$k_t,q_t$ 分别是写入键与读取查询，$v_t$ 是记入的值，$\alpha_t,\beta_t$ 是遗忘和写入强度。
取同一单位键、初始状态零，两次写入 2 和 7；若衰减、写入均为一，第二次只写差额 5，最终查询读到 7。
若第二次写入系数为一半，结果为 4.5。
把键长度放大而不归一化会改变误差修正的大小，以上覆盖性质也会失效。

## 实现

```python
import torch
from torch.nn.functional import normalize


def scan(q, k, v, decay, write, state):
    rows = []
    for t in range(len(q)):
        key = normalize(k[t], dim=0)
        state = decay[t] * state  # [Dk,Dv]
        correction = v[t] - key @ state
        state = state + write[t] * torch.outer(key, correction)
        rows.append(q[t] @ state)
    return torch.stack(rows), state


torch.manual_seed(42)
q, k = torch.randn(2, 8, 4)  # 各为 [S,Dk]
v = torch.randn(8, 3)
a, b = torch.rand(2, 8)
zero = torch.zeros(4, 3)
full, end = scan(q, k, v, a, b, zero)
left, mid = scan(q[:3], k[:3], v[:3], a[:3], b[:3], zero)
right, resume = scan(q[3:], k[3:], v[3:], a[3:], b[3:], mid)
torch.testing.assert_close(full, torch.cat([left, right]))
torch.testing.assert_close(end, resume)
# 相同单位键在无遗忘、完整写入时覆盖旧值
unit = torch.tensor([[1., 0.], [1., 0.]])
target = torch.tensor([[2.], [7.]])
rows, _ = scan(unit, unit, target, torch.ones(2), torch.ones(2), torch.zeros(2, 1))
torch.testing.assert_close(rows, target)
print(full.shape, end.shape)
```

- 训练尝试块内并行、块间传状态，按同步边界检查累计与逐步扫描是否一致。
- 解码让状态头在连续地址上读写，先测状态能否在片上复用，再讨论带宽。
- 分支生成时复制或保存状态检查点，丢弃候选后回到已提交前缀的精确步号。

## 近期模型

Jamba 交错 Mamba 与注意力；MiniMax-01 混用 Lightning Attention 与 softmax，M2 等后续检查点应重新核查，不能把整个 M 系列视作同一层表。
Qwen3-Next 以三层 Gated DeltaNet 配一层门控注意力；Kimi Linear 使用 KDA 与 MLA。
3:1、7:1 表示层数安排，不直接给出端到端倍速。
用 [[inference-engines|引擎]] 分别检查长文复制、短问答、状态大小与吞吐。
[Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) · [Kimi Linear](https://arxiv.org/abs/2510.26692) · [MiniMax-01](https://arxiv.org/abs/2501.08313)

Kimi Linear 与 Qwen3-Next 都需恢复相容的块末状态，却不能交换状态布局。
与 [[frontier-llm-architectures|旗舰架构]] 对比时，分别报告短文、长复制和关联覆盖结果。
KV 的量化误差影响读取；递归状态的舍入误差还能经后续更新传播。

## 常见误解

- **误区：固定状态就是零显存。**　**回答要点：**每步固定状态仍有头数、维度和精度成本。用头数、状态矩阵和批量算字节，短上下文时它甚至可能比显式历史大。
- **误区：滑窗与递归都只见最后几个词。**　**回答要点：**滑窗保留局部原始键值，递归矩阵压缩了已有内容。递归可保留旧摘要，却不能像有索引的原始记录那样任意读取。
- **误区：每四层有一次全注意力就保证检索正确。**　**回答要点：**插入全注意力层提供检索机会，不能保证精确复制。需测证据距离、干扰键相似度及训练样本覆盖。
- **误区：递归训练也必须一次只执行一个位置。**　**回答要点：**训练用并行扫描与解码用递归是同一模型的不同执行方式。按块重排乘法后可有不同并行度，验证数学输出和浮点误差。
- **误区：两个请求可复用同一可写状态。**　**回答要点：**共享前缀后各自第一次写入必须隔离，否则一个回答会改变另一个的历史。
