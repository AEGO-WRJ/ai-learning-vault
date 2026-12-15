## 直觉示例

固定一个问题，训练前 chosen 和 rejected 的概率分别是 0.30、0.20，训练后变为 0.25、0.10。
胜负比从 1.5 变成 2.5，偏好损失可以改善；若部署只关心抽到好答案的频率，绝对概率下降就值得调查。
剩余质量流向了其他回答，是否流向劣质或分布外响应要靠新采样验证。

把同题三种回答的概率从 (0.4,0.3,0.3) 调成 (0.35,0.15,0.5)，第一项胜过第二项的比值变大，第一项本身却下降。
若第三项是跑题的套话，离线偏好损失下降仍可能伴随自由生成变差。
训练日志必须同时列胜者、败者、长度和未纳入偏好对的候选；只看一个分类准确率不能告诉你概率移到了何处。

## 原理

### 问题根源与演进脉络

从带 KL 代价的最优策略反解奖励，相当于用策略相对参考的似然比表示偏好。
每个提示有自己的归一化常数，同题比较让未知常数消去；若胜者和败者实际来自不同提示或不同系统模板，这个消去步骤不再成立。
对数似然要在相同的 tokenizer、温度口径与响应掩码下计算，提示本身不纳入回答分数。
对参考概率做离线缓存时要保存这些条件。

在偏好对中只差一个标点与两条完全不同的长回答，都只贡献一条比较记录。
检查标签一致性、重复配对和数据难度，区分策略把参考分布整体移走与学会特定偏好的两种变化。
对高梯度样本检查人工标注特别重要。

### 核心机制逐层剖析

在 [B,2,T] 的响应对中用对齐的 logits 取实际 token 的条件概率，把有效回答位置求和，分别减去冻结参考的序列和，再对胜负作差。
已正确排序且差距大的对得到小梯度，排反的对权重大；同一参数同时服务许多样本，单对的差分方向不能约束某个回答的绝对似然。
若奖励评估同样偏好长回答，其胜率也可能随长度上升。
实验需控制生成预算、保留同长配对和独立盲评，并测试部署分布上的自由生成。

离线数据只有标注者比较过的行动。
长短回答的总对数概率随长度累积，不同参考模型、EOS 掩码和偏好构造都可能产生长度偏差。
报告 chosen/rejected 的总量与每 token 均值、长度匹配子集、保留题上的自由生成。
可加入 chosen SFT 项；CPO 结合偏好与行为克隆，SimPO 调整长度归一化与间隔，这些都需作为独立消融。

### 工程对比与选型权衡

|方法|所需数据与锚点|优化对象与取舍|核验与选择|
|---|---|---|---|
|DPO|成对偏好与冻结参考|对相对 logprob 差做 logistic 分类|同一提示下比较完整回答|
|IPO|偏好对与参考|用平方损失追踪有限目标间距，可避免无限拉开可分数据|检查目标间距与正则尺度|
|SimPO|偏好对，无外部参考|比较平均每 token logprob，显式加入目标间隔|统计长度归一化后的绝对分数|
|KTO|可用未配对的好 / 坏标签|相对参考点对收益与损失赋权，依赖标签分布|验证正负样本比例与来源|

## 公式

固定 $x$，最大化 $\sum_y\pi(y)r(y)-\beta D_{KL}(\pi\|\pi_{\rm ref})$，引入归一化乘子，对 $\pi(y)$ 求导。
参考分布支持集上解为
$$
\pi^*(y)=\pi_{\rm ref}(y)e^{r(y)/\beta}/Z(x),\quad
r(y)=\beta\log\frac{\pi^*(y)}{\pi_{\rm ref}(y)}+\beta\log Z(x).
$$
同一 $x$ 的两回答相减消去 $\log Z$。
代入 Bradley–Terry，令 $u_j=\log\pi_\theta(y_j|x)-\log\pi_{\rm ref}(y_j|x)$，$\Delta=u_w-u_l$：
$$
L=-\log\sigma(\beta\Delta),\qquad
\nabla L=-\beta\sigma(-\beta\Delta)(\nabla\log\pi_w-\nabla\log\pi_l).
$$
更新鼓励两条梯度的差向量。
在共享参数、多个样本和归一化约束下，它没有对 $\log\pi_w$ 单独设下界。
上例两条概率双降与目标改善一致；单看 margin 无法定位剩余质量去了哪里。

令参考对数比在两答案上相同，beta=0.5，差距由 0 增至 2，判别概率由 0.5 升至约 0.731，梯度系数绝对值从 0.25 降至约 0.134。
它乘的是两个序列对数梯度之差；即使分类已经容易，也需观察独立任务的回答质量。

## 实现

```python
import torch
from torch.nn import functional as F

def loss_from_probs(policy, reference, beta):
    # [chosen, rejected, 其余候选]，只对同题前两项比较
    log_ratio = policy.log() - reference.log()
    gap = log_ratio[0] - log_ratio[1]
    return -F.logsigmoid(beta * gap)

ref = torch.tensor([.4, .3, .3])
first = ref.clone()
second = torch.tensor([.35, .15, .50])
for p in (ref, first, second):
    torch.testing.assert_close(p.sum(), torch.tensor(1.))
before = loss_from_probs(first, ref, .5)
after = loss_from_probs(second, ref, .5)
assert after < before
assert second[0] < first[0] and second[1] < first[1]
assert second[2] > first[2]

beta = .5
gap = torch.tensor(2., requires_grad=True)
loss = -F.logsigmoid(beta * gap)
loss.backward()
expected = -beta * torch.sigmoid(-beta * gap.detach())
torch.testing.assert_close(gap.grad, expected)
assert -.14 < gap.grad < -.13
unseen = second[2] - first[2]
assert unseen > 0
print(before.item(), after.item(), unseen.item())
```

- 缓存参考分数时绑定模板、词表和响应掩码。
- 使用稳定的 logsigmoid，对长序列以 FP32 求和。
- 分别记录两条回答的每词与整句似然，外加独立生成评测。

## 近期模型

[[2305.18290|DPO 原文 §4]] 用策略对数比重参数化奖励。
相比 [[rlhf-ppo-gae|在线 PPO]]，省去训练时的在线 rollout，但数据分布固定。
若部署出现新工具或回答形式，可收集该分布上的新比较对，再检查绝对似然与胜率。
[SimPO](https://arxiv.org/abs/2405.14734) · [KTO](https://arxiv.org/abs/2402.01306) · [CPO](https://arxiv.org/abs/2401.08417)

与 [[grpo-dapo-rlvr|在线验证]] 比较时，反复优化同一离线偏好对不会产生未见过的状态；可以补采当前部署分布上的回答再做标注，但要留出更新后策略的独立评估集。

## 常见误解

- **误区：DPO 不需要监督信息。**　**回答要点：**DPO 没有单独部署的奖励模型，偏好标注及其假设仍决定训练信号。指出标签是同题的胜负关系，并检查来源。
- **误区：log Z 对任意两题都可消去。**　**回答要点：**每个条件提示有独立配分函数，模板也属于条件。
- **误区：偏好损失下降就说明胜者概率上升。**　**回答要点：**margin 增大只保证参考校正后的相对关系改善，chosen 绝对概率可能下降。给出第三个候选吸收概率质量的反例。
- **误区：beta 等于学习率。**　**回答要点：**训练中的 beta 同时涉及隐式奖励尺度与 KL 正则解释，不能简单等同学习率。分析其同时缩放判别间距与梯度权重的作用。
- **误区：长度归一化必然无偏。**　**回答要点：**对长度归一化会改变优化目标；评估时需保留长短回答各自的任务质量。区分改变训练目标与对测试长度分层评价。
