## 直觉示例

同一批 token 中，代码标点和自然语言词可能需要不同的特征变换。
把一个大 FFN 替换为很多小专家，每个 token 只访问少数几位。
若所有 token 都选中同一位，其余设备即使空闲，最慢的队列仍决定本轮结束时间。

八个专家若各能按时处理 256 个位置，1024 个 token 每个选两个，平均负载刚好是 256。
若某专家收到 600 个位置，其余设备早早完成，整批依然被等待拖住。
将容量裁到 256 虽能缩短尾部，却要决定其余位置的计算路径。
检查输出质量和每个专家的直方图，通常比一个“平均激活参数量”更能说明实际行为。

## 原理

### 问题根源与演进脉络

稠密网络扩大前馈宽度时，容量与每词计算同步增长。
条件计算让不同输入访问不同参数，于是可以增加专家总量而仅激活少数支路。
得到的稀疏性在专家选择维上，而被选到的矩阵内仍是稠密乘法。
模型越大，与激活无关的驻留问题越明显：一批中的不同 token 合起来可能触达几乎所有专家。

容量预留使形状规则，却产生填充或丢弃。
不等长分组能保留所有位置，但要高效处理小矩阵。
均衡的专家也可能集中访问同一节点，应按微批记录最慢目的链路。

### 核心机制逐层剖析

将输入展平成 [T,D]，路由投影输出 [T,E]；选择索引与混合权重都是 [T,K]。
派发时保留原 token 位置和第几个选择，按专家重排。
每个专家得到不同长度的矩阵，计算后用逆索引乘门控系数并累加回 [T,D]。
共享专家不参与竞争，单独相加。
跨机时这对应发送、分组计算、回收两次交换。
训练可用偏置或辅助损失引导选择，二者对梯度路径的影响不同；推理时临时改偏置会改变生成的函数。

细粒度专家通过缩小中间维增加可选组合。
[[distributed-parallelism|专家并行]] 还要计入远程派发和全体权重驻留。

### 工程对比与选型权衡

|机制|操作位置|要观察什么| 选型时的核对项 |
|---|---|---| --- |
|Top-K|路由器从 token 表示算专家分数|选择频率、原始分数与最终混合权重| 小批解码关注分组选取开销 |
|容量限制|为每个专家预留批内槽位|溢出率、被丢弃 token 的残差路径| 有严格静态容量的设备 |
|Dropless / MegaBlocks|块稀疏乘法处理变长分组|调度、填充与尾部开销| 大批训练需要保住每个位置 |
|Switch 辅助损失|在训练目标中惩罚不均衡|均衡梯度和任务梯度的权衡| 检查任务损失与均衡权衡 |
|动态偏置|只调整下次选专家的排序|负载高时降低偏置，用原分数混合| 检查分组统计周期与响应速度 |
|共享专家|所有 token 均经过固定支路|共性知识与路由容量的分工| 常见特征有共同处理路径 |

## 公式

$$
I_t=\mathrm{TopK}_i(s_{ti}+b_i),\qquad
y_t=E_s(x_t)+\sum_{i\in I_t}\frac{s_{ti}}{\sum_{j\in I_t}s_{tj}}E_i(x_t).
$$
设 8 个等宽路由专家、1 个同宽共享专家，每个 token 选 2 个路由专家。
专家权重共 9 份，专家计算约 3 份。
对 1024 个 token 理想均匀分配时每个路由专家收到 256 个位置，容量因子 1.25 对应 320 个槽，不代表永不溢出。

$E_i$ 是路由专家，$E_s$ 是共享支路，$s$ 为原始亲和分，$b$ 仅参与入选排序；具体模型还可能对路由权重整体缩放。
若两位专家的原分为 0.6 和 0.3，归一化权重分别为三分之二和三分之一。
对返回标量 9 和 3，路由结果为 7，再加共享输出。
把偏置也放入混合权重将得到不同答案，即使入选名单相同。

## 实现

```python
import torch
def dispatch_scores(logits, bias, top_k):
    scores = logits.float().sigmoid()
    ids = (scores + bias).topk(top_k, dim=-1).indices
    weights = scores.gather(-1, ids)
    return ids, weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)

@torch.no_grad()
def balance(bias, global_counts, step):
    target = global_counts.float().mean()
    bias.add_(step * (target - global_counts).sign())

torch.manual_seed(4)
tokens, experts, hidden = 6, 4, 3
x = torch.randn(tokens, hidden)  # [T,D]
weights = torch.randn(experts, hidden, hidden)
logits = torch.randn(tokens, experts)
bias = torch.zeros(experts)
ids, mix = dispatch_scores(logits, bias, 2)
out = torch.zeros_like(x)
for e in range(experts):
    row, slot = torch.where(ids == e)
    partial = (x[row] @ weights[e]) * mix[row, slot, None]
    out.index_add_(0, row, partial)

# 独立逐 token 参考，覆盖重复目的位置的加法
ref = torch.stack([
    sum(mix[t, j] * (x[t] @ weights[ids[t, j]]) for j in range(2))
    for t in range(tokens)
])
torch.testing.assert_close(out, ref)
counts = torch.bincount(ids.flatten(), minlength=experts)
assert counts.sum() == tokens * 2
balance(bias, counts, 0.01)
print(counts.tolist(), bias.tolist())
```

- 分桶时保留逆映射和门控权重，结果用加法规约，不能把同一位置的多个返回互相覆盖。
- 分组 GEMM 减少小矩阵单独启动，测量专家行数是否足够填满计算单元。
- 跨机先按节点聚合可减少重复发送；均衡更新前在同一统计组聚合计数。

## 近期模型

Mixtral 8×7B 使用八选二。
DeepSeek-V2 主模型采用 160 个路由专家与 2 个共享专家，V3 主模型采用 256 个路由专家与 1 个共享专家；V3 的主要均衡机制之外仍有序列级辅助项。
Qwen3 的 MoE 与 Kimi 的潜空间专家探索各有独立配置；LatentMoE 将专家计算移入较窄表示空间，还需计入上下投影。
参见 [[2405.04434|DeepSeek-V2]] 与 [[frontier-llm-architectures|检查点对照表]]。
[V3 报告](https://arxiv.org/abs/2412.19437) · [Mixtral](https://arxiv.org/abs/2401.04088)

[[2412.19437|V3]] 的节点限制减少目的节点；同样的 Top-K 可以产生不同 IB 流量。
用 [[moe-ep-deepep|专家并行]] 对照组合 GEMM、共享支路与交换的重叠。
估算 Mixtral 和 V3 显存时还要标注各卡所持专家和复制策略。

## 常见误解

- **误区：每词只选四个专家，显存只需四份。**　**回答要点：**按所有设备的权重放置和量化精度列完整账，再单算当前 token 的算术。
- **误区：路由熵高就不会有慢卡。**　**回答要点：**同时记录最慢目的节点收到的字节数和等待时间。
- **误区：偏置越大专家输出权重越大。**　**回答要点：**分别打印选中索引及原分归一化后的系数。
- **误区：共享专家只是备用分支。**　**回答要点：**共享专家每步都执行，其计算必须单列。共享输出与路由合成同时参与最终表示，不依赖路由失败。
- **误区：把结果写回原 token 就完成了归并。**　**回答要点：**每个 token 有多个贡献，逆置换后要按正确门控累加，并确认共享路径只加一次。
