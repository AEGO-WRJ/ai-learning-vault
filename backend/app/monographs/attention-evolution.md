## 直觉示例

把 32 个查询头想成拿着不同问题的读者。
MHA 为每人备一份索引，GQA 让几人共用索引，MLA 则保存一份可投影到各头的压缩记录。
它们改变了 [[kv-cache|逐步解码的存储账本]]。

把 32 个查询头分成 8 组，同一历史位置只写 8 对键值。
假设头宽 128、每元素 2 字节，一层一个位置从 16 KiB 降至 4 KiB。
若实现为给每个查询头真的复制出一份键值，再把复制张量永久留在缓存，账面优势会消失。
逐头记录它读取哪一组，并检查物理分配，是理解通道共享的第一步。

## 原理

### 问题根源与演进脉络

训练时许多查询行可以同时使用权重，生成时每个请求每轮只有一个新的位置。
上下文越长，每步读取过去所有键值的成本越明显。
MHA 为每个头保留自由的匹配空间。
MQA 将键值全面共享，GQA 在两端之间选择组数；这些是需要训练或适配的参数化方式。
随意平均已经训练好的头不能保证原模型质量。

另一条路线是在共享潜空间中保留每个历史 token 的内容。
若升维是线性变换，就可以重新结合矩阵乘法，把展开键的代价移到查询侧。
位置旋转依赖每个历史位置，无法像固定矩阵那样整体移出历史循环；这解释了解耦位置键的存在。
压缩通道和选择历史位置还可以组合，两种设计有不同错误模式。

### 核心机制逐层剖析

标准 Q 为 [B,Hq,1,D]，K/V 为 [B,Hkv,S,D]。
对第 h 个头找它所在的组，沿 S 产生分数并独立做 softmax；同组两头的内容查询不同，概率行也不同。
MLA 下把缓存改为 [B,S,C] 的联合潜变量与较窄位置键，先算查询的潜空间分数，再与位置分数相加，最后统一归一化。
值投影可以移到本头对潜变量加权之后。
若把内容和位置分别归一化再相加，会改变竞争关系；示例专门保留共享的同一行概率。

压缩通道不等于限制位置。
滑窗或稀疏选择改变可见集合；[[2205.14135|FlashAttention]] 保留稠密语义，只重排访存。

### 工程对比与选型权衡

|机制|每位置、每层的缓存元素|表达与工程代价| 选型时的核对项 |
|---|---|---| --- |
|MHA|$2h d$|各头独立，读历史的带宽高| 带宽足够且需保持检查点原生结构 |
|MQA|$2d$|共享一对 KV，各头保留自己的 Q| 最小 KV 预算，注意分片复制 |
|GQA|$2g d$|每组共用 KV，内核需避免物理复制| 多数通用解码内核可按组复用 |
|MLA|$d_c+d_R$|共用低秩潜变量与位置键，吸收投影后直接读潜空间| 需支持潜空间与位置支路的内核 |

## 公式

按列向量写一头的内容分量，$c_j=W^{DKV}h_j$，$k_j=W^{UK}c_j$。
则

$$
(W^Q h_t)^\top W^{UK} c_j
= ((W^{UK})^\top W^Q h_t)^\top c_j .
$$

值投影也可移到每头加权求和之后。

设 $h_t$ 为当前隐藏向量，$c_j$ 为历史位置 $j$ 的缓存，$W^{UK}$ 把潜变量升到一个头的键宽度。
由于内积对矩阵乘法的伴随关系，只要两个路径采用一致的缩放和掩码，二者在实数域给出相同分数。
例如潜维 512、位置维 64、BF16，两项合计每位置每层 1152 字节，32K 位置为 36 MiB。
该例没有计分页尾部、张量并行复制与工作区，也不能用 1152 直接去除整步实测时延。

## 实现

```python
import torch
def content_scores(h, cache, wq, uk):
    # h:[B,H], cache:[B,S,C], wq:[D,H], uk:[D,C]
    q_latent = h @ (uk.T @ wq).T
    return torch.einsum("bc,bsc->bs", q_latent, cache)

torch.manual_seed(7)
batch, length, hidden = 2, 11, 12
heads, dim, latent, pos_dim = 4, 6, 5, 2
x = torch.randn(batch, hidden)
c = torch.randn(batch, length, latent)
key_pos = torch.randn(batch, length, pos_dim)
values = []
for head in range(heads):
    wq = torch.randn(dim, hidden)
    uk = torch.randn(dim, latent)
    uv = torch.randn(dim, latent)
    q_pos = torch.randn(batch, pos_dim)
    bias = torch.einsum("bd,bsd->bs", q_pos, key_pos)
    explicit_keys = c @ uk.T  # [B,S,D]
    explicit = torch.einsum("bd,bsd->bs", x @ wq.T, explicit_keys)
    absorbed = content_scores(x, c, wq, uk)
    torch.testing.assert_close(explicit, absorbed, atol=1e-4, rtol=1e-4)
    attn = ((absorbed + bias) / (dim + pos_dim)**0.5).softmax(-1)
    direct = torch.einsum("bs,bsd->bd", attn, c @ uv.T)
    compact = torch.einsum("bs,bsc->bc", attn, c) @ uv.T
    torch.testing.assert_close(compact, direct)
    values.append(compact)

out = torch.stack(values, dim=1)
assert out.shape == (batch, heads, dim)
print(out.shape, c.numel() + key_pos.numel())
```

- 在同组查询之间复用键值 tile，避免 repeat 物化带来的显存读写。
- 解耦旋转支路先对齐头编号与位置偏移，再以同一缩放系数合成 logits。
- 矩阵吸收可离线预处理权重；每步用长短两种序列验证舍入和运行时布局。

## 近期模型

DeepSeek-V2/V3 缓存潜变量与解耦键；V3.2、V4 的稀疏或压缩层需按具体检查点核算。
[V4 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

Qwen 的 GQA 与 Qwen3-Next 的混合层不能套同一公式。
Kimi Linear 交错 KDA 与 MLA，MiniMax-01 也保留 softmax 层。

由 [[2405.04434|V2]]、[[2412.19437|V3]] 对照潜维。
先沿 [[transformer-norm-ffn|残差骨架]]、[[positional-encoding-rope|位置旋转]]、[[linear-hybrid-attention|递归状态]] 画注意力路径，再区分 [[moe-architecture|专家]]、[[scaling-laws|预算]] 与 [[mtp-and-objectives|训练目标]] 的独立成本。
对 [[frontier-llm-architectures|具体检查点]] 分别测预填充和解码。

## 常见误解

- **误区：同组头对历史有完全相同的权重。**　**回答要点：**共享 KV 不等于共享注意力分布，查询仍按头计算。分别写出两行查询与同一键的点积，只有键和值被共享。
- **误区：任何矩阵都能穿过旋转吸收。**　**回答要点：**吸收依赖线性映射；含位置旋转的部分不能照搬同一合并。固定升维可以转置到查询侧，逐位置旋转则让矩阵依赖历史索引。
- **误区：减少读的位置与减少每位置字节等价。**　**回答要点：**稀疏连接可能错过远处证据，要单测长距离检索。前者改变可见证据集合，后者改变通道表示，应分别做检索与质量测试。
- **误区：节省四倍 KV 就会快四倍。**　**回答要点：**缓存压缩率不能直接换成端到端加速比。分别测投影、读缓存、归一化、输出以及请求排队的用时。
- **误区：解耦支路可以各自做 softmax。**　**回答要点：**两项分数属于同一个位置的联合打分，先相加再沿全部可见位置竞争。
