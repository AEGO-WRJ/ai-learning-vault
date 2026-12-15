## 直觉示例

四张卡各自有专家。
假设每个 token 请两位专家处理，所有人都选中了同一位专家时，其他三张卡会提前结束并等待。
即使路由矩阵看上去很稀疏，步耗时仍可能由这条最拥挤的接收队列决定。

四个专家分别放在四张卡上，某一批十二个词却有九个都选中同一位专家。
平均每卡只有三个分派，实际需等最忙的卡处理九个。
若按平均数预留容量，多出的词可能被丢弃或另行路由。
把 token、专家和目的节点画成三列，
用同一批真实路由分别统计每专家计算量与跨节点字节，就能看见两种不同的拥塞。

用相同 token 总数构造均匀批和单热点批，就能隔离分派倾斜。

## 原理

### 问题根源与演进脉络

稠密张量并行中每个 rank 对固定形状执行工作，专家并行首先要等待输入路由才能知道接收数量。
Top-K 把同一 token 复制给多个专家，若它们位于同一节点，跨机入口可以先送一份，再在节点内转发。
这样的通信优化影响远端载荷，却不减少每个专家实际计算的 token 数。
训练中的长期均衡约束也不能保证单个微批均衡。

令两位专家接收完全相同的 token，却采用不同权重。
回收时若把门控系数与排序后的结果错配，总发包数和输出形状都会正确，数值却错误。
以小批逐词逐专家的直接计算作基准，可定位这种静默错配。

### 核心机制逐层剖析

打包路由表保存原 token 号、专家号、门控权重和逆置换。
先按目的 rank 排列 [U,H] 激活，再交换计数和载荷；分组 GEMM 只处理各专家收到的行，回收时按逆映射加权相加。
没有分派的专家应得到长度零的合法片段，不能误用上一批的缓冲。
反向仍需按相同路由恢复梯度。
记录最慢专家和跨机链路等待，单看集合通信总字节无法解释同步尾部。

EP 按专家切权重，TP 切同一专家矩阵，两者可组合。
dropless 实现允许桶大小变化，避免简单容量截断丢弃 token；仍需为高负载 rank 留足缓冲。
均衡可通过辅助损失或动态偏置调节选择，不能取代对链路热点的测量。

### 工程对比与选型权衡

|阶段|数据所有者的变化|应记录的量|核验与选择|
|---|---|---|---|
|Top-K 与分桶|源 rank 为 token 记录目的专家、原位置和权重|分 rank 的发送计数矩阵|用可逆索引标出原始词号|
|Dispatch All-to-All|按目的 rank 传送隐藏向量与元数据|跨节点字节数、最忙端口|按目的节点校验收发计数|
|Grouped GEMM|每个 rank 对本地专家的变长批做乘法|每专家 token 数、最慢完成时刻|核对空专家和小 GEMM 利用率|
|Combine All-to-All|将专家结果送回源 rank，按原位置加权|重排成本、返回消息精度|回传权重与原 token 的对应关系|

## 公式

设全组 $U$ 个 token、每个路由到 $k$ 个专家，隐藏维 $H$、每元素 $b$ 字节。
逐专家发送、每个返回向量同精度时，若远端分派比例为 $\rho$：
$$
V_{\rm dispatch}=\rho UkHb,\qquad V_{\rm roundtrip}=2\rho UkHb.
$$
这是全组发送有效载荷，接收端不要再计为发送。
在均匀独立分布下有 $P$ 个 rank 时，$\rho\approx1-1/P$；若同一节点先合并重复目的地，跨节点副本应按每 token 的不同节点数计算。
例：1024 个 token、两选、宽 4096、BF16，
派发总载荷 16 MiB；四卡均匀时预计远端 12 MiB。

若两个入选专家落在同一远端节点，分层协议可在跨机方向传一次向量，节点内仍须交给两个消费者。
反之各在一个远端节点时要过两次跨机入口。
Top-K 相同但网络流量可以不同，均衡专家计数也不能替代节点扇出统计。

## 实现

```python
import torch

torch.manual_seed(8)
x = torch.randn(4, 3)  # [U,H]
routes = torch.tensor([[1, 2], [1, 0], [2, 1], [1, 2]])
gates = torch.tensor([[.8,.2], [.3,.7], [.4,.6], [.1,.9]])
experts = torch.randn(4, 3, 3)
tokens = torch.arange(4).repeat_interleave(2)
dest = routes.flatten()
weight = gates.flatten()
order = dest.argsort(stable=True)
assigned = dest[order]
owner = tokens[order]
packed = x[owner]
outputs = torch.empty_like(packed)
for expert in range(len(experts)):
    use = assigned == expert
    outputs[use] = torch.tanh(packed[use] @ experts[expert])

combined = torch.zeros_like(x)
combined.index_add_(0, owner, outputs * weight[order, None])
reference = torch.zeros_like(x)
for i in range(x.size(0)):
    for j in range(routes.size(1)):
        e = routes[i, j]
        reference[i] += gates[i, j] * torch.tanh(x[i] @ experts[e])
torch.testing.assert_close(combined, reference)
counts = dest.bincount(minlength=4)
assert counts.tolist() == [1, 4, 3, 0]
print(counts.tolist(), combined.shape)
```

- 先验证 token 逆置换及门控加权，对重复目的地做单元对照。
- 计数通信与载荷通信分别计时，保留空组情形。
- 调节通信内核占用的 SM，检查与专家矩阵乘法争用的程度。

## 近期模型

[[2412.19437|DeepSeek-V3 §2.1.2、§3.2]] 的 node-limited routing 先选择候选节点，再选专家，以减少跨 IB 扇出。
DeepEP 针对机内 NVLink、跨机 RDMA 的不对称性组织 dispatch/combine。
训练或大 prefill 可让双微批交错派发与计算；
decode 每步 token 少，低延迟路径、消息启动和冷门专家等待更重要。
参见 [[pipeline-1f1b-dualpipe|流水重叠]]、[[moe-architecture|专家路由]]。
[DeepEP 实现](https://github.com/deepseek-ai/DeepEP)

与 [[collective-comms-topology|集合通信原语]] 对照时，一定分开训练、大批 prefill 及低批 decode 的消息大小与可覆盖计算量。
DeepEP 提供专门通信实现，能否改善完成时间还需记录专家倾斜、网卡亲和和最小微批。

## 常见误解

- **误区：专家数均匀等于负载均匀。**　**回答要点：**专家数量均分到各卡并不能确保每卡收到相同工作量。看每批专家接收计数和最忙 rank 完工时间。
- **误区：门控权重可在派发前任意乘入输入。**　**回答要点：**Top-K 产生多条专家分派，回收时需要按原 token 聚合。考虑非线性专家，检查输出加权的代数位置。
- **误区：所有分派都离开本机。**　**回答要点：**局部专家产生载荷但无需跨网；跨节点流量不能直接按全部激活估算。按唯一目的节点数与每 token 实际分派分别统计。
- **误区：dropless 就没有拖尾。**　**回答要点：**不丢词只保证保留工作量，最忙专家仍拖慢同步。
- **误区：异步调用一定掩盖通信。**　**回答要点：**异步 collective 若没有独立就绪的计算可覆盖，仍会出现在关键路径上。画出与其并发且不依赖结果的 GEMM 时间窗口。
