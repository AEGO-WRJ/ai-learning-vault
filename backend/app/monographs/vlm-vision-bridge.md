## 直觉示例

同一张票据缩小后，页眉仍可辨，行尾的小数点却消失了。
提高分辨率能留下细节，也增加语言模型要读的视觉 token；连接器决定哪些信息能进入下一层。

设一页单据用四块高清切片和一张缩略图送入语言模型。
切片中的数字都很清楚，模型却把右下角金额认作左上角订单号。
先检查每个特征的图号、行列、原图坐标和缩略图标识是否一起送入。
只有把局部细节放回同一张页面的关系里，模型才有条件回答“合计下面一行”；单纯增加像素有时只是给它更多无序的数字。

## 原理

### 问题根源与演进脉络

视觉编码器给出空间网格，语言主干接收自回归序列。
接口要同时解决宽度、长度和顺序三个问题。
训练时仅更新连接器，可以检验两种预训练表示之间是否存在容易学习的映射；
随后解冻视觉塔或主干会改变特征分布，原来的映射质量要重新评价。
区分 OCR、整图描述与参照定位，三者依赖的局部粒度明显不同。

AnyRes 切片需要记录裁剪窗口、重叠边界与全图缩放比例。
可以用一条横跨两个切片的细线测坐标拼接，用每块的四个角标测旋转；
若文字恢复而跨栏对应关系变差，优先排查缩略图及几何标识，而非盲目增加查询数。

### 核心机制逐层剖析

若编码器给 [B,H,W,C]，先按图内的相邻窗口重排为 [B,H/2,W/2,4C]，再投影到语言隐藏维。
把展平序列直接每四项分组，会把同一行连续四格当成方块；遇到切片边界甚至把两张图连在一起。
测试时为每格填入坐标编号，逐个读取合并结果。
输入中视觉占位符的个数还要等于真实送入的向量数，右填充、缩略图或批内多图都可能使计数错位。

固定画布会拉伸或补边。
AnyRes 以切片保留局部细节，再用缩略图补全全局位置；原生动态分辨率将长宽对齐到 patch 网格，按实际网格编码。
NaViT 的 packing 可把不同形状图像放在同一批，仍须隔开不同图像的注意力。

二维位置或 MRoPE 将空间顺序送入模型；合并时若打乱行列，文本仍可生成，指向具体区域的问题却会出错。

### 工程对比与选型权衡

|连接方式|输出长度|信息与成本|核验与选择|
|---|---|---|---|
|逐 patch MLP|$N$|只变通道维，保留空间粒度，LLM 前缀较长|长表格首选保留空间身份再检查预算|
|2×2 PatchMerger / Pixel-Unshuffle|$N/4$|邻域移入通道，重排可逆，后续降维可能损失细节|核对奇数边长的补齐和四邻居顺序|
|Q-Former|固定查询数 $Q$|查询跨注意力读取图像；固定预算利于控制上下文，局部文字需专门验证|细粒度 OCR 要检查小字覆盖|
|AnyRes 切片|缩略图加多块局部前缀|需保留块的全图位置和尺度|缩略图与切片附不同的位置标识|

## 公式

原图高宽 $H,W$ 均可被 patch 边长 $p$ 和合并倍数整除时，令 $g$ 为合并窗口边长，$d,b$ 为输出宽度与元素字节数：
$
N=HW/p^2,\qquad N_v=N/g^2,\qquad M=N_v d b .
$
取 $448\times448$ 图像、$p=14$，得到 1024 个 patch，2×2 合并后 256 个 token。
单头显式 FP16 注意力分数矩阵需 $2N^2$ 字节，即 2 MiB；这是一个中间张量，不是整个 ViT 的峰值。
合并若放在 ViT 之后，只降低后续语言侧成本。
更多帧会增加 [[kv-cache|KV 常驻量]]。

若输出每格有 4096 通道，单图 256 个 BF16 向量需 2 MiB，仅计送入语言主干的前缀。
两处同为 2 MiB，生命周期不同。
边长翻倍使网格位置四倍。

## 实现

```python
import torch
from torch.nn import functional as F

def neighbors(grid):
    # [B,H,W,C]，只在右侧、底部补边
    b, h, w, c = grid.shape
    x = F.pad(grid, (0, 0, 0, w % 2, 0, h % 2))
    rows, cols = x.size(1) // 2, x.size(2) // 2
    x = x.reshape(b, rows, 2, cols, 2, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, rows, cols, 4*c)

torch.manual_seed(1)
grid = torch.arange(15.).reshape(1, 3, 5, 1)
packed = neighbors(grid)
assert packed.shape == (1, 2, 3, 4)
assert packed[0, 0, 0].tolist() == [0, 1, 5, 6]
assert packed[0, -1, -1].tolist() == [14, 0, 0, 0]
valid = neighbors(torch.ones_like(grid))
assert valid.sum() == grid.numel()

projection = torch.randn(4, 8)
prefix = (packed @ projection).flatten(1, 2)
assert prefix.shape == (1, 6, 8)
# 缩略图与原图分别打包，再登记它们的前缀切片
small = neighbors(grid[:, ::2, ::2])
small_prefix = (small @ projection).flatten(1, 2)
joined = torch.cat((prefix, small_prefix), dim=1)
offset = prefix.size(1)
torch.testing.assert_close(joined[:, offset:], small_prefix)
print(joined.shape, offset)
```

- 按图分段后重排，用奇数宽的测试图验证 padding。
- 合并与线性投影可融合，融合前后要逐行核对权重通道顺序。
- 对齐投影视觉数与占位数，缓存原始网格元数据用于坐标还原。

例中的右下角单元只有一个真实 patch，另外三个通道来自填充。投影无权把它们当作三块新的内容；向后传递有效范围才能正确映射回源图。

## 近期模型

Qwen2-VL 和 Qwen2.5-VL 使用动态网格、空间合并与多模态旋转位置编码；
Qwen3-VL 的 interleaved MRoPE 重新分配各轴频率，还引入多层视觉特征。
[Qwen3-VL 技术报告](https://arxiv.org/abs/2511.21631)

DeepSeek-VL 使用混合视觉编码，VL2 的动态切片与空间降采样需要分别看预处理器和投影层。
[[2406.09246|OpenVLA]] 接入视觉特征后生成动作，[[2304.13705|ACT]] 直接预测动作块。
可用 [[thor|六帧项目]] 记录视觉前端与控制周期的不同计时边界。
[DeepSeek-VL2](https://arxiv.org/abs/2412.10302)

对照 [[vit-siglip-encoders|视觉塔]]、[[visual-token-compression|预算]] 与 [[multimodal-mrope|网格坐标]] 核对接口。
生成、证据与机器人下游分别见 [[unified-multimodal-models|生成路径]]、[[vlm-hallucination-grounding|区域核验]]、[[vla-action-heads|动作接口]] 和 [[vla-edge-deployment|时延]]。

## 常见误解

- **误区：统一隐藏宽就能直接接入。**　**回答要点：**MRoPE 提供位置结构，视觉内容仍依赖编码与对齐训练。用对齐训练前后的检索或问答区分形状相容与语义相容。
- **误区：合并四格就是取四格均值。**　**回答要点：**Pixel-Unshuffle 先重排，信息损失可能发生在随后的投影。列出重排与有参数投影两步，并检验邻居次序。
- **误区：裁成更多小图一定读得更准。**　**回答要点：**缩略图提供全局上下文，不能恢复切片缝隙中的位置关系。用跨切片的标题和表头测试视觉上下文。
- **误区：固定查询对所有任务一样好。**　**回答要点：**画出小字号或多目标任务随查询预算的曲线。
- **误区：语言前缀缩短会加速所有阶段。**　**回答要点：**语言侧 token 减半并不意味着视觉编码器计算减半。分别计时视觉塔、连接器与语言预填充，标出各自输入长度。
