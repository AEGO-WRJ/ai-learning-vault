## 直觉示例

把一张车票切成方片，打乱顺序后仍能找到印着“北京”的碎片，却难以判断它是出发地还是目的地。
视觉编码需要同时保存局部内容和排列关系；用整图标题监督时，模型还可能只学到“这是一张票”。

用两张相同面积的图做检索，一张是单个物体，另一张是密集价签。
缩到固定正方形后，前者还可辨认，后者的两个相邻数字可能在同一采样格里。
保持长宽比能少丢一些横向细节，却会产生不同长度的序列；若把两图拼起来共用普通注意力，第二张图的字符甚至会受第一张图内容影响。
测试时只替换第一张，观察第二张特征是否变化。

## 原理

### 问题根源与演进脉络

从像素到相似度，中间经过两次不同的压缩。
共享投影先把每个局部像素块映成一个向量，随后编码器与池化头再把整图变成一个向量。
全局匹配任务奖励能区分图像的信号，若训练集的字幕只提到“商店”，文字笔画丢失也可能不影响目标。
选择视觉塔时，需先决定下游是查找同一张图，还是读出图里哪一行写着价格。

把同一图像与两个同义标题放进批，互为负例会惩罚模型已经学到的语义不变性；可按数据标识识别重复配对，再分开评价图文检索和稠密定位。
前者需要跨图可比的全局尺度，后者需要同图内区分相邻 patch 的细粒度变化。

### 核心机制逐层剖析

对形状 [B,C,H,W] 的输入，核宽和步幅都取 p 的卷积输出 [B,D,H/p,W/p]；按行展平才得到 [B,N,D]。
一批中图像长度各异时记录每图起止偏移，位置编码在各自网格生成。
池化也按偏移独立归约，再将图文向量单位化。
若跨设备收集负样本，要核对重复描述是否被错当作负例，以及损失除以图像数还是图文对数。
同一组 logits 可以切成块计算 sigmoid；在各块分别做 softmax 会改变其分母。

取 $224\times336$、$p=16$，网格为 $14\times21$，共有 294 个局部向量。
若用于 OCR，应检查传给 [[vlm-vision-bridge|连接器]] 的局部特征；单个全局检索向量难以指出具体文字位置。

### 工程对比与选型权衡

|设计|进入模型的信号|约束与代价|核验与选择|
|---|---|---|---|
|CNN|滑动窗口内共享卷积核|局部性与平移等变先验强，深层逐步扩大感受野|逐层跟踪感受野；检查下采样造成的混叠|
|ViT|不重叠 patch 经相同线性映射，再加位置向量|全局注意力可在首层联系远处区域，需要数据教会模型哪些联系重要|检查 patch 边界处笔画是否断开|
|CLIP|归一化图文向量的批内相似度矩阵|按行、列分别分类，候选对共享归一化分母|多卡对齐时确认分母含哪些文本|
|SigLIP|对每一对图文作匹配判别|可分块累加，不用全局 softmax；负例采样与偏置仍影响梯度|检查负样本比例与偏置初始化|
|NaViT|不同长宽比的网格拼接为一个计算批|位置按图重置，注意力和池化都要隔离样本|同时隔离池化、注意力与位置坐标|

## 公式

令 $s_{ij}=\alpha u_i^\top v_j$，图文成对排在对角线。
CLIP 的图到文 InfoNCE 为
$$
L_{i2t}=-B^{-1}\sum_i\log\frac{\exp s_{ii}}{\sum_j\exp s_{ij}}.
$$
与文到图的转置损失取平均。
SigLIP 令 $y_{ii}=1$、其余为 $-1$，学习偏置 $b$，最小化
$$
L=-B^{-1}\sum_{ij}\log\sigma(y_{ij}(s_{ij}+b)).
$$
当 $B=3$ 时有 3 个正对与 6 个负对。
把所有分数同时加常数不会改变行 softmax，却会改变 sigmoid 的判别阈值。

取三张图和三句描述，全部相似度为零且偏置为零，每行分类损失是 log 3。
逐对二分类的每对代价是 log 2，按三张图归约得到 3 log 2；两者数值不能直接比较。
把某一错配分数调高，只影响 sigmoid 中对应项，却会进入同一行和同一列的分类分母。

## 实现

```python
import torch
from torch.nn import functional as F

torch.manual_seed(5)
image = torch.randn(1, 3, 8, 12)  # [B,C,H,W]
weight = torch.randn(6, 3, 4, 4)
grid = F.conv2d(image, weight, stride=4)
tokens = grid.flatten(2).transpose(1, 2)
patches = F.unfold(image, 4, stride=4).transpose(1, 2)
torch.testing.assert_close(tokens, patches @ weight.flatten(1).T)

def packed_attention(x, groups):
    scores = x @ x.T / x.size(-1)**0.5
    same = groups[:, None] == groups[None, :]
    return scores.masked_fill(~same, -torch.inf).softmax(-1) @ x

x = tokens[0]
other = torch.randn(3, x.size(1))
group = torch.tensor([0]*6 + [1]*3)
y = packed_attention(torch.cat((x, other)), group)
altered = packed_attention(torch.cat((x, other + 30)), group)
torch.testing.assert_close(y[:6], altered[:6])

scores = torch.randn(3, 3)
labels = 2 * torch.eye(3) - 1
sigmoid = -F.logsigmoid(labels * scores).sum() / 3
chunks = [-F.logsigmoid(y * s).sum() for y, s in
          zip(labels.split(1), scores.split(1))]
torch.testing.assert_close(sigmoid, sum(chunks) / 3)
print(tokens.shape, sigmoid.item())
```

- 对齐 patch 展平次序与二维坐标，再做位置插值。
- 批内长度差异大时用分段注意力，记录实际有效位置数。
- 对比学习按块累加时保持全局归一化口径，先用小批全矩阵作参照。

## 近期模型

SigLIP 2 将图文监督与局部表征学习结合，并提供支持原生长宽比的 NaFlex 变体。
[[2409.12191|Qwen2-VL]] 则让原生分辨率 ViT 输出变长网格，用合并层控制语言前缀长度。

[SigLIP 2](https://arxiv.org/abs/2502.14786) · [NaViT](https://arxiv.org/abs/2307.06304)

DeepSeek-VL 的混合编码器从 SigLIP 和 SAM 获取不同尺度的特征；[[2406.09246|OpenVLA]] 的 DINOv2 与 SigLIP 沿通道拼接对应位置，兼顾空间结构和语言语义。
检查输入裁剪是否对齐，再解释特征融合。
可从 [[2010.11929|ViT 精读]] 的图 1 追踪 patch 投影。
[DeepSeek-VL](https://arxiv.org/abs/2403.05525)

密集任务另取视觉塔末层之前的空间特征，比较保持相同图像预算时的字符识别与整图检索。
更换编码器也要重训或校准投影层，特征宽度相等不足以保证语义坐标系一致。

## 常见误解

- **误区：全局相似度高就能证明文字读对。**　**回答要点：**对比预训练能建立语义对应，但整图检索分数无法证明小字可辨。用局部数字替换试验检查整图池化的盲区。
- **误区：等面积图片可随意拉成正方形。**　**回答要点：**记录缩放前后字符宽高，比较最细笔画。
- **误区：逐对损失不需要负例。**　**回答要点：**SigLIP 消除了跨候选的分母，批内负样本的选择仍会改变学习信号。分别统计真实负对与重复字幕造成的假负对。
- **误区：拼接后只要重置位置即可。**　**回答要点：**packing 时若只重置位置而允许跨图注意力，会泄漏同批其他样本的信息。替换相邻图并检验目标图的特征不变性。
- **误区：换一个同宽视觉塔无需重新对齐。**　**回答要点：**冻结旧连接器时对照相同任务的局部与全局误差。
