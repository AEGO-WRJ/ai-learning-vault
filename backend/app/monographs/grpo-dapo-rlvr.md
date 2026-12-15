## 直觉示例

同一题采样四条答案，核对结果为 0、1、1、0。
模型无须等价值网络学会“这道题有多难”，即可比较哪条轨迹比同组平均更好。
若全组都答错，四个零只说明目前缺少成功样本，不能告诉模型该提高哪一种错误解法的概率。

同一道数学题采样四次，奖励分别为 0、0、1、1，均值为一半，组内就能给成功轨迹相对正信号。
另一道题四次全错，即使都写出很长推理，也没有相对优劣。
动态采样可以换进一组有差异的题，但被换掉的轨迹已经产生了计算成本。
看一眼训练批中“每题都很有区分度”之前，先问为组成这一批总共采了多少题。

## 原理

### 问题根源与演进脉络

当最终答案可由独立程序核对，奖励可直接来自结果。
它降低对偏好模型的依赖，也把判分器的容错边界带入训练。
一个等价分数可能因字符串不一致被错判，模型也可能学会输出多个候选骗取匹配。
固定同题条件以回报均值作基线可省掉价值模型，
但减均值只能消除题内共同偏置；不同题型的难度与回报方差仍会影响有效权重。

若把所有问题的奖励混在一个维度标准化，模型会把易题与难题的绝对回报当作动作优劣。
按题分组之后再统计有效组比例，有助于发现本轮训练实际集中在边缘难度，
而非常难或非常简单的题型都缺乏相对信号。

### 核心机制逐层剖析

把 [Q,G,T] 的轨迹按题分组，仅真实采样的动作位置参与代理损失。
组内标准差采用总体还是样本估计应注明，组大小一时尤其要处理分母。
按序列先平均会让长短回答各一票，按动作总数平均则长轨迹占更多项。
DAPO 调整上裁剪允许低概率但有益的动作增权，并对超长回答处理截断偏差。
任何训练曲线都应同时记录每题采样次数、熵、上界命中率、终止原因及独立正确率。

验证器可检查数学等价性、运行独立测试或检验结构约束。
只比较答案字符串容易误杀等价解；公开用例给奖励时也可能出现投机。
训练与终验应使用分离的题目、判题器或测试集。
工具的实际运行结果需来自执行日志。

### 工程对比与选型权衡

|机制|作用位置|工程观测|核验与选择|
|---|---|---|---|
|GRPO|同题组归一化回报，替代 learned critic|组内方差、有效问题数、rollout token|组内先按题对齐再算均值|
|Clip-Higher|分开设定上下裁剪界，给低概率动作的上调留空间|熵、上界命中比例、生成多样性|扫描上界同时观察熵|
|Dynamic Sampling|补充采样，筛选回报有差异的组|额外生成成本、题型难度分布|记录生成成本与被淘汰难题比例|
|Token-Level Loss|将有效动作 token 放在同一个归约分母|长轨迹贡献更多 token，检查长度偏置|分开两种归约下的长度权重|
|Overlong Reward Shaping|在超长区间逐渐引入惩罚|截断率、短答偏置、接近边界时的正确率|区分正常长解和被上限截断|

## 公式

对大小 $G$ 的组取 $A_i=(r_i-\bar r)/(\sigma_r+\epsilon)$，同一回答中的动作共享该优势。
令 $\rho_{it}=\pi_\theta(a_{it}|s_{it})/\pi_{\rm old}(a_{it}|s_{it})$。
经典按序列平均的形式为
$$
J=\frac1G\sum_i\frac1{T_i}\sum_t
\left[\min(\rho_{it}A_i,\operatorname{clip}(\rho_{it},1-\epsilon_l,1+\epsilon_h)A_i)-\beta k_{it}\right].
$$
$k_{it}$ 表示参考 KL 的估计；实现要注明是否启用。若 $\rho=1$ 且忽略 KL，组优势均值为零，初始标量目标可接近零。梯度含各行动方向的加权和，不会因标量抵消而自动消失。Token 均值以 $\sum_i T_i$ 为分母，序列长度不同时初值未必为零。

在上述四条样本中总体标准差为 0.5，优势为 (−1,−1,1,1)。
假设前两条各 2 词、后两条各 6 词，概率比全为 1 且无 KL，
序列均值为零，token 均值却是 (−4+12)/16=0.5。
这个差异纯粹来自归约，不能把它读成策略已经比旧策略更优。

## 实现

```python
import torch

def normalize(rewards):
    # [Q,G] 同题轨迹，共用总体标准差
    centered = rewards - rewards.mean(1, keepdim=True)
    std = rewards.std(1, keepdim=True, correction=0)
    return centered / std.clamp_min(1e-6)

r = torch.tensor([[0., 0., 1., 1.], [0., 0., 0., 0.]])
adv = normalize(r)
assert not adv[1].any()
lengths = torch.tensor([2, 2, 6, 6])
valid = torch.arange(6)[None, :] < lengths[:, None]
log_ratio = torch.zeros(4, 6, requires_grad=True)
ratio = log_ratio.exp()
advantages = adv[0, :, None]
raw = ratio * advantages
clipped = ratio.clamp(.8, 1.28) * advantages
value = torch.minimum(raw, clipped)
sequence_mean = ((value * valid).sum(1) / lengths).mean()
token_mean = value[valid].mean()
torch.testing.assert_close(sequence_mean, torch.tensor(0.))
torch.testing.assert_close(token_mean, torch.tensor(.5))
sequence_mean.backward()
assert log_ratio.grad[valid].abs().sum() > 0
assert not log_ratio.grad[~valid].any()
useful_groups = r.amax(1) > r.amin(1)
assert useful_groups.tolist() == [True, False]
print(adv.tolist())
print(sequence_mean.item(), token_mean.item())
```

- 跨设备收齐同题奖励再标准化，保留生成版本。
- 将零方差组与奖励器超时分开计数。
- 裁剪命中率按优势符号记录，同时报告实际采样 token 总量。

## 近期模型

DeepSeekMath 引入 GRPO。
[[2501.12948|DeepSeek-R1 初版]] 区分 R1-Zero 从基座直接 RL 的实验与 R1 的冷启动流程；报告以个例说明复查思路的 “aha moment”，其出现频率仍需独立统计。
DAPO 公布四项训练调整及基于 verl 的实现，采样开销与省去 [[rlhf-ppo-gae|critic]] 的收益需分别核算。
[DeepSeekMath](https://arxiv.org/abs/2402.03300) · [DAPO](https://arxiv.org/pdf/2503.14476)

比较 [[rlhf-ppo-gae|价值基线]] 时还应计入旧策略打分与多个采样缓存。
R1 的成功轨迹可以提供候选推理行为，却不能仅凭一次自我纠错就推出模型在所有难题上都稳定反思。

## 常见误解

- **误区：组内全错仍能算出负优势。**　**回答要点：**全错组的负面标签本身无法提供组内相对偏好。手算中心化回报和标准差，检查其它正则是否仍工作。
- **误区：loss 为零说明梯度为零。**　**回答要点：**初始 loss 靠近零不代表策略已收敛，要同时看梯度、熵与成功率。看不同动作的对数梯度方向能否相消。
- **误区：动态采样免费提高利用率。**　**回答要点：**critic-free 省去了价值模型的训练与驻留，多个 rollout 仍消耗缓存和时间。把被筛掉的 rollout 也计入每道有效题成本。
- **误区：长序列只有一种合理权重。**　**回答要点：**对照序列与 token 两种分母和实际目标。
- **误区：通过验证器就等同深度理解。**　**回答要点：**用同义题、隐藏测试和不同答案格式做独立复核。
