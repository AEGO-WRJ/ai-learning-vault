## 直觉示例

四台机器各持有同一个参数向量的一份梯度。
更新前，各卡要知道对应元素之和。
若下一步只由一张卡更新其中四分之一，最后把完整向量复制给所有卡就成了多余的通信。
先写下每块数据的最终所有者，再选 collective。

八张卡各自算出同一组参数的梯度。
把每卡 128 MiB 的梯度搬到一张卡相加，中心卡的链路就成了瓶颈。
环形实现让每卡同时发送和接收不同分块；结束时每个位置都有而且只包含八份贡献。
若训练改成每卡只更新八分之一参数，做完整 AllReduce 会把其余七份结果也传回本地，却没有人使用它们。

## 原理

### 问题根源与演进脉络

集合通信首先规定调用结束后谁拥有哪些元素。
ReduceScatter 的前提是输入各卡有同语义的待归约值；AllGather 的前提是各卡已经持有目标张量的不同部分。
专家路由时每个目的卡需要不同样本，两种原语都不直接表达这种置换。
布置进程组前先画张量所有权，再把逻辑环映射到机内与机间的实际链路，避免让多个高流量边争用同一网卡。

树形算法减少短消息的轮数，环形算法在足够长的连续块上更容易摊薄启动开销。
若出现异常慢的单个 rank，先对照 GPU 与网卡亲和关系、链路是否共用端口，再判断是否是算法选择问题。

### 核心机制逐层剖析

把每个 rank 的 [N,C] 梯度按行分块。
第一个阶段分块在环上逐跳累加，第二阶段只复制已归约的块。
每一跳既读输入又写输出，归约顺序改变还可能导致浮点最低位变化。
算法带宽按逻辑消息计算，总线带宽需要考虑算法复制系数；不能把一个双向总量与单向有效率直接比较。
异步提交返回只说明操作入队，消费者要等相应完成事件，才可以覆写发送缓冲或开始依赖该结果的计算。

Ring 将 $M$ 字节切为 $N$ 份。
ReduceScatter 阶段每轮传一块并累加，经过 $N-1$ 轮每卡得到一块完整的和；AllGather 再轮转这些归约块。
小消息启动延迟占比高，树形算法可能更合适。
NCCL 依据拓扑、消息大小等选择算法，NVSwitch 提供机内交换结构。
跨节点要核对网卡与 GPU 的亲和性和多条流是否共享上行端口。

### 工程对比与选型权衡

|原语|四卡输入|每卡输出|典型调用位置|核验与选择|
|---|---|---|---|---|
|AllReduce|各有完整形状的部分和|完整的逐元素和|DDP 梯度、TP 行并行输出|消费完整和时才收回全部块|
|ReduceScatter|同上|归约结果的一段|ZeRO 梯度所有者|仅在所有者更新时省掉回传|
|AllGather|各有不同的连续分片|按 rank 顺序拼好的完整张量|FSDP 层前取参|按参与者次序重建布局|
|All-to-All|每卡有发往每个目的地的块|来自各源的对应块|MoE 路由、Ulysses 转置|每目的地核对发送和接收长度|

## 公式

令 $\alpha$ 为一轮启动延迟，$B$ 为持续单向有效带宽，忽略归约算术与拥塞：
$$
V_{\rm send}=2\frac{N-1}{N}M,\qquad
t_{\rm ring}\approx 2(N-1)\alpha+V_{\rm send}/B.
$$
四卡、每卡输入 128 MiB，每卡发送 192 MiB，并接收 192 MiB。
400 Gb/s 单向线速换算为 50 GB/s；H100 SXM 的 900 GB/s NVLink 是双向聚合规格。
实测时须统一方向、消息大小与单位。
[H100 规格](https://www.nvidia.com/en-us/data-center/h100/)

八卡 128 MiB 时每卡发送 224 MiB。
理想单向有效 50 GB/s 对应约 4.70 ms，尚未加十四轮启动成本；
若假设机内有效单向带宽为 400 GB/s，则约 0.59 ms。
这是教学带宽给出的下界，交换拓扑、消息分块、与计算争用的 SM 都会改变实测曲线。

## 实现

```python
import torch

def reduce_scatter(inputs):
    # [rank, 全长] -> 各 rank 上的一个归约块
    width = inputs.size(1) // inputs.size(0)
    chunks = inputs.split(width, dim=1)
    return [chunk.sum(0) for chunk in chunks]

def exchange(messages):
    ranks = len(messages)
    return [[messages[src][dst] for src in range(ranks)]
            for dst in range(ranks)]

ranks = 4
values = torch.arange(ranks * 12).reshape(ranks, 12)
parts = reduce_scatter(values)
complete = torch.cat(parts)
torch.testing.assert_close(complete, values.sum(0))
assert parts[0].numel() * ranks == complete.numel()

outgoing = [[(src, dst) for dst in range(ranks)]
            for src in range(ranks)]
received = exchange(outgoing)
assert received[2] == [(0, 2), (1, 2), (2, 2), (3, 2)]
assert exchange(received) == outgoing
size = 128 * 2**20
sent = 2 * (8 - 1) * size // 8
assert sent == 224 * 2**20
for rate in [50e9, 400e9]:
    print("payload ms", 1000 * sent/rate)
```

- 记录通信组成员及有序 rank，否则拼接正确也会写错分片。
- 用单向有效字节解释链路计数，单列接收与本地复制。
- 在干扰负载下扫消息大小与并发度，显式同步后再计时。

## 近期模型

[[2412.19437|DeepSeek-V3]] 的 H800 集群通过机内 NVLink、跨机 IB 分层传输。
node-limited routing 限制每 token 可到达的节点，再在节点内转发给目标专家。
按 [[moe-ep-deepep|EP 路由流量]] 统计跨节点副本数；用 [[zero-fsdp-sharding|FSDP]] 的参数收集作对照，两者接收方所需数据不同。

FSDP2 的参数收集和 Megatron-Core 的激活归约可使用相同 NCCL 后端，却有不同消息尺寸与就绪顺序。
将 [[distributed-parallelism|并行组]] 投影到网卡，分别测单组独占、多个组同时运行、与 GEMM 并发三种配置。
跨机长尾也应保留最慢 rank 的结果。

## 常见误解

- **误区：ReduceScatter 就是平均切开。**　**回答要点：**ReduceScatter 同时做归约与分段；单独 Scatter 无法合并梯度。用元素编号展示每个输出收到哪些源贡献。
- **误区：AllGather 总能代替 All-to-All。**　**回答要点：**All-to-All 各目的地取得不同消息，不能用 AllGather 的内存账本代替。先算各目的卡真正需要多少元素，再算冗余副本。
- **误区：链路规格可以直接相除。**　**回答要点：**900 GB/s 与 400 Gb/s 的数字不能直接相除，方向口径也需统一。统一位与字节、单向与双向、有效与峰值口径。
- **误区：带宽最优一定最快。**　**回答要点：**带宽最优描述理想大消息的载荷；短消息还受启动、拥塞及拓扑约束。从启动延迟和消息长度推导小消息的例外。
- **误区：异步调用返回即可复用内存。**　**回答要点：**区分主机返回、设备开始和工作完成三个事件。
