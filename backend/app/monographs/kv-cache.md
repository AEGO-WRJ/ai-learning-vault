## 直觉示例

处理第 101 个 token 时，前 100 个位置的隐藏状态已经确定。
每一层沿用 $K_{1:100},V_{1:100}$，只为当前位置生成一行 Q、K、V。
省下了旧位置的投影计算，代价是让历史 KV 常驻显存，并在下一步再次读取。

给两条请求安排同一批槽，一条已有 100 个词，另一条只有 3 个。
两者都只新增一个位置，但不能统一把缓存索引写成 100。
若短请求读到未初始化页，形状检查仍会通过，生成结果却受别的历史污染。
服务端必须单独维护每条序列的已提交长度、逻辑位置和有效页映射，并明确何时可以回收这个槽。

## 原理

### 问题根源与演进脉络

缓存依赖因果性：固定权重、位置和有效前缀，附加新词不会改变旧位置的逐层表示。
新查询仍要读取过去。
改变适配器或双向可见范围就可能失去这个条件。

### 核心机制逐层剖析

以逻辑布局 [B,Hkv,S,D] 为例，每步只在该序列的尾部写一行。
连续拼接会反复复制已有历史，按最大长度预留则需要付空位成本。
分页将序列下标先除以块长，再查每请求的块表，末块内偏移直接取余。
两分支仍可共享只读整块；第一次写共享尾部前要分离所有权。
回滚草稿时逻辑长度先回到已提交位置，物理页则等最后一次设备读写结束后复用。
分配、可见性、计算和回收是四个不同事件。

Prefill 允许许多查询共享权重；Decode 每条请求通常只新增一行查询。
长历史的私有 KV 读取不能像权重那样在不同请求间共享。

合批可提高权重乘法的算术强度，最终仍受算力、带宽或可用缓存约束。

### 工程对比与选型权衡

| 结构 | 每层每位置缓存 | 相对 MHA 的 KV 存储 | 质量与实现取舍 | 选型时的核对项 |
|---|---|---|---| --- |
| MHA | 每个查询头各有一对 K/V | 1 | 各头独立，长上下文开销大 | 检查原生 KV 头数与投影宽度 |
| MQA | 所有查询头共享一对 K/V | $1/n_q$ | KV 最省，头间共享最强；转换后需验证质量 | 广播共享时不要复制物理缓存 |
| GQA | 每组查询头共享一对，共 $n_{kv}$ 组 | $n_{kv}/n_q$ | 保留组间差异；内核应复用 K/V，避免物理复制 | 测量同组查询的内核内复用 |
| MLA | 每位置保存低秩联合潜向量及解耦的位置键 | 依潜维和位置维而定 | 通过投影恢复所需信息；权重吸收、位置编码与内核需配套 | 按检查点确认是否保留位置键 |

## 公式

每头在本组历史上计算：

$$
o_t=\operatorname{softmax}\!\left(\frac{q_t K_{1:t}^{\top}}{\sqrt{d_h}}\right)V_{1:t}.
$$

同层宽、等长且无共享前缀时，常驻字节为

$$
\text{Bytes}_{\text{KV}}=2\cdot L\cdot B\cdot S\cdot n_{kv}\cdot d_h\cdot b .
$$

取 Llama-3-8B 的 32 层、8 个 KV 头、头宽 128，以 FP16 每元素 2 字节计算。
单条序列每 token 是 131,072 字节。
32 条各长 8192 的序列共 **34,359,738,368 字节，即 32 GiB（34.359738368 GB）**。
权重、工作区、页尾空槽与分配器开销另计。
长度不同时用各条序列长度之和替代 $BS$。

字节是常驻量，实测 HBM 流量还取决于内核和缓存命中。

$L,B,S,n_{kv},d_h,b$ 分别为层数、批量、长度、KV 头数、头宽与每元素字节。
页长 16、请求长 33 时需 3 块，已分配 48 而有效 33；逐请求取整才是实际页池占用。

## 实现

```python
import torch


def attend(q, keys, vals):
    # q:[B,Hq,1,D]；keys/vals:[B,Hkv,S,D]
    groups = q.shape[1] // keys.shape[1]
    k = keys.repeat_interleave(groups, dim=1)
    v = vals.repeat_interleave(groups, dim=1)
    logits = (q @ k.transpose(-1, -2)) / q.shape[-1]**0.5
    return logits.softmax(dim=-1) @ v


torch.manual_seed(8)
batch, heads, kv_heads, length, dim = 2, 4, 2, 7, 8
q = torch.randn(batch, heads, length, dim)
keys = torch.randn(batch, kv_heads, length, dim)
vals = torch.randn_like(keys)
cache_k = torch.empty_like(keys)
cache_v = torch.empty_like(vals)
# 只写入当前位置，未写入的尾槽不能进入注意力
incremental = []
for t in range(length):
    cache_k[:, :, t].copy_(keys[:, :, t])
    cache_v[:, :, t].copy_(vals[:, :, t])
    current = q[:, :, t:t+1]
    incremental.append(attend(current, cache_k[:, :, :t+1], cache_v[:, :, :t+1]))

k = keys.repeat_interleave(heads // kv_heads, dim=1)
v = vals.repeat_interleave(heads // kv_heads, dim=1)
scores = (q @ k.transpose(-1, -2)) / dim**0.5
mask = torch.ones(length, length, dtype=torch.bool).tril()
ref = scores.masked_fill(~mask, float("-inf")).softmax(-1) @ v
torch.testing.assert_close(torch.cat(incremental, dim=2), ref)
print(cache_k.shape, ref.shape)
```

- 示例为数值对照显式重复 KV 头；实际融合内核应直接从同组缓存广播，避免展开存储。
- 块表与有效长度一起传入内核；验证不等长批、过页边界及分支共享后的写时复制。
- 分配和归还要等待最后的 GPU 事件，读取未写入的槽即便数值有限也属于错误。

## 近期模型

Llama 3 和部分 Qwen 检查点按 KV 组存储。
V2/V3 的联合潜变量需使用另一套字节公式。

Gemma 的窗口层限制驻留长度，Kimi Linear 还需保存递归状态。
FP8 KV 可减小载荷，但要测试长距离检索与反量化成本。
用 [[2309.06180|分页分配]] 核对页池，再测 [[2205.14135|融合内核]] 的实际带宽。

[[2405.04434|V2]] 与 [[2312.07104|SGLang]] 分别改变表示宽度和前缀复用。
命中共享块后仍需访问历史；比较时列出长度、实际精度与页尾浪费。

## 常见误解

- **误区：缓存会让一步生成与上下文长度无关。**　**回答要点：**按可见历史列读字节，再把页表和量化元数据单列。
- **误区：所有 prefill 都一定满算力。**　**回答要点：**Prefill 和 Decode 都有矩阵乘法。要判断瓶颈，应先看矩阵形状、实际带宽与 Tensor Core 利用率。短提示、小批量与长注意力分别测算，不能只看阶段名称。
- **误区：把 KV 展开到全部查询头也是同样省显存。**　**回答要点：**GQA 减少 K/V 投影头和缓存宽度，查询头仍各自产生注意力分布。直接重复存储 K/V 会抵消节省。区分逻辑广播、临时展开与永久存储。
- **误区：提高总吞吐就代表每个用户更快。**　**回答要点：**提高 batch 常会增加总吞吐；当单轮耗时或等待时间增长时，单用户 TPOT 也会变长。应同时记录两条曲线。检查队列等待、每步执行时间和首次响应分位数。
- **误区：相同文字前缀总能直接复用。**　**回答要点：**核对分词、模型权重、适配器、逻辑位置以及多模态条件，任一变化都可能改变缓存。
