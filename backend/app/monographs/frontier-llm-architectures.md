## 直觉示例

要让两台机器支撑同样多的长对话，
先问每层保留什么、每步读哪些权重、专家是否跨卡。
参数总数接近的模型，可能一个卡在 KV 读取，另一个卡在路由交换。
下面以公开具体检查点为单位读配置。

一份部署计划把 32 层模型统统按 GQA 预留历史；
另一个检查点却每四层才有一个能直接读取全历史的层，其他层保存固定状态。
对短序列，额外固定矩阵可能更贵；对长序列，缓存斜率又可能显著降低。
若只按总参数推算同一并发，
会把一台机器报为“可容纳”却在首批长请求后耗尽缓存。
先列每层状态，再叠加请求批量。

## 原理

### 问题根源与演进脉络

部署单位是具体权重版本。
记录归一化、查询与 KV 头数、滑窗、专家数量和多步预测头。
激活参数相近的模型仍可能读不同数量的历史或发送不同流量。
权重驻留与批内复用分开估算。

模型卡给出算法，而缺少内核的运行时可能展开潜变量。
未知的精度、路由和部署用时应标为待测。

### 核心机制逐层剖析

按层为每个请求建立状态描述。
GQA 通常需要 [S,Hkv,D] 两份张量，
MLA 吸收路径需要每位置的联合潜变量与位置键，递归层可能需要每头一张状态矩阵并保留少量卷积历史。
滑窗采用 min(S,W) 而且要区分物理覆盖和逻辑位置继续增长。
注意力之外稠密权重可被同批查询共享，稀疏专家的驻留与本步被激活的集合仍要分开。
计算总量时最后才考虑分片复制、页尾取整及精度的元数据，避免对所有模型简单除以 TP 大小。

### 工程对比与选型权衡

|检查点|注意力与缓存|FFN / 专家|归一化与位置|精度线索与服务关注点|
|---|---|---|---|---|
|Llama 3 8B|GQA，按 KV 组存储|稠密 SwiGLU|RMSNorm / RoPE|部署精度可选；优先算权重与 KV 流量|
|DeepSeek-V2 / V3 主模型|MLA，潜变量与位置键|细粒度路由 + 共享专家|RMSNorm / 解耦 RoPE|V3 报告 FP8 训练及 MTP；需潜空间内核与 EP|
|Qwen2.5 7B / Qwen3 8B|GQA，分组 KV|所列两版为稠密门控 FFN|RMSNorm / RoPE，Qwen3 有 QK-Norm|分别核对上下文与 YaRN 设置|
|Qwen3-Next 80B-A3B|Gated DeltaNet 交错门控注意力|稀疏 MoE|按层读取状态、位置与归一化配置|同时管理递归状态和全注意力 KV|
|Kimi K2 Base / Kimi Linear|前者 MLA，后者 KDA 与 MLA 交错|按具体检查点核查专家配置|位置处理随层类型变化|前缀命中必须同时恢复对应层状态|
|GLM-4.5|GQA|细粒度 MoE，有共享支路|RMSNorm / RoPE|检查路由与原生多步预测支持|

## 公式

统一算每个请求的状态字节数：
$$
M=S\sum_{\ell\in G}2n_{kv,\ell}d_{h,\ell}b_\ell
+S\sum_{\ell\in M}(d_{c,\ell}+d_{R,\ell})b_\ell
+\sum_{\ell\in H}M_{\rm state,\ell}.
$$
$G,M,H$ 分别为全上下文 GQA、吸收形式 MLA 和固定状态层。
若 32 个同构 GQA 层中只保留 8 个，历史 KV 主项降到四分之一，但还须加 24 层递归状态、卷积缓存和分页开销。
窗口层的有效长度按窗口截断。

$S$ 为历史长度，$d_c,d_R$ 是潜维和解耦位置维，$b$ 是每元素字节。
固定状态项还要乘该层实际头数。
用每位置 4096 字节的 32 层模型，8192 词每请求恰为 1 GiB；若只剩八个同宽全层并额外加入二十四层各 64 KiB 的教学状态，结果为 256 MiB 加 1.5 MiB。
这里是假设性布局，不是对某个商用模型的显存实测。

## 实现

```python
def state_bytes(layers, length):
    total = 0
    for layer in layers:
        if layer["kind"] == "recurrent":
            total += layer["state_bytes"]
        else:
            positions = min(length, layer.get("window", length))
            total += positions * layer["elements_per_token"] * layer["bytes_per_element"]
    return total

def layout(kind, elements, width=2, window=None):
    spec = dict(kind=kind, elements_per_token=elements, bytes_per_element=width)
    if window is not None:
        spec["window"] = window
    return spec


length = 8192
gqa = layout("gqa", 2 * 8 * 128)
mla = layout("mla", 512 + 64)
window = layout("local", 2 * 8 * 128, window=1024)
state = dict(kind="recurrent", state_bytes=128 * 128 * 4)
dense = [gqa] * 32
hybrid = [state, state, state, gqa] * 8

full = state_bytes(dense, length)
mixed = state_bytes(hybrid, length)
assert full == 32 * length * 4096
assert mixed == full // 4 + 24 * state["state_bytes"]
assert state_bytes([window], 2048) == state_bytes([window], 1024)
assert state_bytes([mla], 1) == 1152
# 比较两个独立请求；未假设前缀共享或 TP 复制
print(full, mixed)
print(sum(state_bytes(hybrid, s) for s in (1024, length)))
```

- 配置解析保留每层的状态形状；页池按物理分配粒度取整，再核对实际设备字节。
- 对同一模型做不同上下文的差分测试，固定容量截距与逐词增长斜率分开核对。
- 对 TP 按组记录头复制与分片；MoE 另记专家所有者，避免对总峰值机械除以卡数。

## 近期模型

[Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) 与 [Kimi Linear](https://arxiv.org/abs/2510.26692) 均需检查混合层类型。
GLM-4.5 的专家配置另见[公开配置](https://huggingface.co/zai-org/GLM-4.5/blob/main/config.json)。

[[2405.04434|V2]] 可从论文复核潜变量，[[2412.19437|V3]] 另给 FP8 训练流程与节点限制路由。与 Qwen3-Next 对照时，先问短查询能否从正确的混合层状态接续，再比较每卡吞吐。仅当权重、精度、提示长度分布和输出预算都标明时，跨模型的服务曲线才有清晰含义。

## 常见误解

- **误区：同一家族可以复用一个资源模板。**　**回答要点：**对照具体 checkpoint 的层表，特别是同名视觉版、稀疏版和长上下文版。
- **误区：文件里是四位就能推定所有算子四位。**　**回答要点：**检查点磁盘格式不能直接推出运行时累加精度。记录磁盘、反量化、累加和缓存各自的数据类型。
- **误区：每词激活量相同即可比较速度。**　**回答要点：**相同激活参数量可以有完全不同的通信与缓存成本。还要对齐微批、局部权重重用、远程专家与历史读取。
- **误区：配置写着支持百万词即可推断长文质量。**　**回答要点：**架构表记录公开规格；服务性能需要统一输入分布与设备实测。分距离评测证据检索，资源曲线、输出正确率与服务达标率分别记录。
- **误区：把所有层按最长历史预留最保险。**　**回答要点：**预留可以防溢出却会降低并发，用每层真实生命周期与容量上界安排工作区。
