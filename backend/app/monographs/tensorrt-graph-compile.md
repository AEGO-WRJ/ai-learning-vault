## 直觉示例

控制循环里有几十个很短的 GPU kernel。
时间线上 GPU 忙几微秒便等 CPU 提交下一条。
把形状和地址固定的调用序列捕获成图，
下次只提交一次 replay；
若 GPU 本来一直在忙，省下的 CPU 时间未必改变控制周期。

一轮控制包含一百个小 kernel，
CPU 每八微秒才能交付下一个，GPU 只做五微秒，设备时间线就有空隙。
如果换成一个耗时两毫秒的大矩阵乘法，省掉几十次发射对关键路径影响会很小。
把固定输入数组的地址保留，第二轮仅更新里面的值；若误将新张量替换了捕获时的缓冲，回放可能重复使用上一帧。

## 原理

### 问题根源与演进脉络

编译改变布局和融合，构建还可能搜索策略。
CUDA Graph 减少主机重复发射同一组短核的开销。
输入拷贝、排队与设备计算应另外计时。

动态形状要求引擎知道可接受范围。
TensorRT 的 min/opt/max profile 影响候选策略；在优化形状很快不保证边界形状也快。
对经常出现的 batch、分辨率、token 数建有限个桶，未命中时选择合法回退。
分桶太粗会浪费填充算术，太细会制造大量编译、图实例与静态工作区。

### 核心机制逐层剖析

以输入 [B,C,H,W] 的图像模型为例，先准备生命周期覆盖所有回放的缓冲，在旁路流预热，确保惰性初始化不进入捕获。
处理一帧时把有效数据写到对应桶的绑定地址，等待写入完成后发射图；输出若复用同一缓冲，消费者必须在下轮改写前读完或复制。
多流与多个请求不能无保护地共用一套静态输入。
用 CPU 计时覆盖提交和同步，再用设备事件区分 GPU 执行；驱动排队时间和上层等待不一定可由单个 event 度量。

CUDA Graph 重放固定依赖和地址的 DAG。
算子融合减少计算图中的中间读写，回放主要减少重复发射。

### 工程对比与选型权衡

|执行栈|图优化与形状|低精度与扩展|准备成本与部署| 选型时的核对项 |
|---|---|---|---| --- |
|Eager PyTorch|逐算子派发，形状灵活|现成算子、扩展与自定义内核|调试快；短 kernel 容易受提交开销限制| 原型验证、动态控制流和回退 |
|torch.compile|Dynamo 捕获，Inductor 生成 Triton 等内核；guard 失效可重编译|融合点算子与部分矩阵路径|需计冷启动与图中断| 重复同形时摊销编译与 guard |
|ONNX Runtime|优化 ONNX 图，由 execution provider 分区|量化算子或后端插件|导出与动态维度支持取决于算子| 检查不支持算子导致的跨分区复制 |
|TensorRT / TensorRT-LLM|构建 engine，按优化 profile 为形状范围选策略|插件、低精度内核、LLM 批处理与 KV 管理|构建与校准较重，需匹配目标器件和软件| 控制目标硬件、插件版本与 profile |

## 公式

若每轮有 $n$ 个串行发射，CPU 提交间隔 $h$、GPU 执行时间 $k$ 均近似恒定，流水进入稳态后主项约 $n\max(h,k)$。
假设 $n=100,h=8\,\mu s,k=5\,\mu s$，eager 主项约 800 μs；若一次 replay 提交耗 8 μs，GPU 工作仍为 500 μs，理想约 508 μs。
实际 5–15 μs 量级的短任务须用本机时间线验证，不能将示例当作实测节省。

$n$ 是每轮短核数量，$h$ 是 CPU 连续提交的间隔，$k$ 是 GPU 单核时长。
最简单的独立流水首个提交后即可重叠；若每个 kernel 后都强制同步，原先的重叠假设就不成立。
若图构建与捕获一次花 300 ms，稳态每轮真的节省 0.3 ms，至少约一千轮才摊平准备成本。
这个盈亏点要用同设备、同形状实测，并把图未命中的回退比例计入平均值。

## 实现

```python
import torch


def project(x):
    return (x * 2 + 1).relu()


def make_runner(sample):
    static = torch.empty_like(sample)
    static.copy_(sample)
    if sample.is_cuda:
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            for _ in range(3):
                project(static)
        torch.cuda.current_stream().wait_stream(warm)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = project(static)

    def run(x):
        if x.shape != static.shape or x.dtype != static.dtype or x.device != static.device:
            raise ValueError("input bucket mismatch")
        static.copy_(x)
        if not static.is_cuda:
            return project(static)
        graph.replay()
        return out.clone()
    return run


device = "cuda" if torch.cuda.is_available() else "cpu"
sample = torch.randn(2, 16, device=device)  # [B,D]
runner = make_runner(sample)
for x in (sample, sample + 1):
    torch.testing.assert_close(runner(x), project(x))
print(device)
```

- 示例在 CUDA 可用时进行捕获，无 CUDA 时走同形参考；不能用 CPU 分支测量图回放。
- 静态地址与形状桶一起管理，并发请求用独立缓冲或明确事件依赖，避免读旧帧。
- 分别统计构建、首次执行、热回放和包含输入输出的墙钟，保留分位数与功耗设置。

## 近期模型

vLLM、SGLang 按模型和工作负载选择整图或分段捕获；Decode 形状容易分桶，混合 Chunked Prefill 还需覆盖不同 token 数。
TensorRT-LLM 的 FP8/FP4 路径依赖 GPU 代际、插件和权重布局。
Jetson Orin 与 Thor 上应分别构建 TensorRT engine，记录功耗模式、温度、图像拷贝与控制循环尾延迟。
[CUDA Graph 指南](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) · [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM)

[[inference-engines|服务引擎]] 的形状桶和调度解决不同问题。
[[thor|Thor 六帧项目]] 应分别记录帧采集、输入写入、GPU 完成及动作返回；缺少单项时序时，不能给图重放或 IPC 分摊收益。

## 常见误解

- **误区：捕获后连输入值都不能改变。**　**回答要点：**验证两次回放使用不同数据、同一地址，结果与 eager 逐项一致。
- **误区：TensorRT 构建等同 CUDA Graph。**　**回答要点：**编译器图优化与 CUDA Graph 捕获可以独立启用。分别画出图级优化减少的算子、回放减少的主机发射。
- **误区：所有长度都独立建图最省时。**　**回答要点：**把每种长度都捕获成一张图会增加显存和启动成本。同时计算图显存、捕获次数、padding 和回退比例。
- **误区：GPU event 就是端到端控制延迟。**　**回答要点：**CUDA event 的设备时间不足以代表机器人从采集到动作的周期。传感器、CPU 调度与下游等待可能在事件区间之外。
- **误区：复用捕获输出不会影响前一请求。**　**回答要点：**下一次回放会覆盖同一地址，交付时约定拷贝或所有权归还。
