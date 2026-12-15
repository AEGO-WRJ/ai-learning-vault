## 直觉示例

教模型解题可以给示范答案、让它比较两份答案，也可以让它自己答题后用测试判分。
三类信号分别回答“模仿谁”“偏向谁”和“当前策略哪里出错”；LoRA 则决定更新哪些参数。

一个基座能算对题，却时常把答案放在验证器读不到的位置。
先用少量规范示范学会输出格式，再让验证器检查内容，就能分辨格式失败与计算失败。
若一开始只用稀疏的最终奖励，十条轨迹可能全部因格式无效而得零分；此时组内比较没有方向。
反过来，若只抄正确答案，学生也未必能从自己走错的中间步骤恢复。

同题还可以保留两个可解析答案做成偏好对，但需要先规定根据什么选胜者。

## 原理

### 问题根源与演进脉络

后训练先决定从谁的分布取得前缀，再决定由谁打分。
SFT 记录示范者会怎么继续，偏好对告诉模型在同一问题下哪条答案较好，在线策略训练从当前模型真实会产生的状态出发。
一个任务可以先后使用这些信号。
建立对照时，固定基础模型、模板、数据切分、采样温度及评价器；若同时换验证器和模型，奖励上升的原因就无法归因。

评估协议也要跟着数据来源走。
若比较 DPO 与在线 RL 却给后者更多独立判分调用，不能简单把差异归给优化目标。
按真实调用数、有效训练词、采样开销和独立测试集表现并列记录，才可解释单项消融。

### 核心机制逐层剖析

把每条记录拆成 prompt、助手动作、环境观察、终止原因以及训练信号。
SFT 只在示范目标算交叉熵，DPO 需要同前缀下胜负两条序列的参考概率，PPO 或 GRPO 要留行为概率与版本。
蒸馏还需要教师对当前前缀的条件分布。
参数是否用 LoRA 是另一维选择；全量训练也能用相同目标。
离线回放时不要把新的教师回复当作学生曾经采出的动作，否则行为概率和用于更新的序列不匹配。

### 工程对比与选型权衡

|方法|样本分布|Critic 与约束|训练信号|核验与选择|
|---|---|---|---|---|
|PPO|旧策略近期 rollout|通常有价值网络，裁剪比值，可加参考 KL|奖励模型或可验证奖励|记录给 reward 的具体轨迹|
|DPO|离线偏好对|无 critic，以参考策略的对数比约束|胜负标签|同题偏好对校验提示模板|
|GRPO|同题采样一组回答|组内基线替代 learned critic，可加 KL|同组可比的标量奖励，如测试结果|统计每题组内有效方差|
|OPD|学生当前策略生成前缀|无需 critic，对齐教师条件分布|逐 token 教师概率，需要教师计算|教师打分的动作空间需一致|

## 公式

冻结基座并令 $W=W_0+(\alpha/r)BA$。
记 $u(y)=\log\pi_\theta(y|x)-\log\pi_{\rm ref}(y|x)$，DPO 单对损失为

$$
-\log\sigma(\beta[u(y_w)-u(y_l)]),\qquad
\hat A_i=(r_i-\bar r)/(\mathrm{std}(r)+\epsilon).
$$

右式为 GRPO 的一种组内标准化。
全组同分时优势为零。
正向 KL $D_{KL}(p_T\|p_S)$ 惩罚漏掉教师质量，反向 KL $D_{KL}(p_S\|p_T)$ 惩罚学生把概率放到教师低概率处；前缀由谁采样与此处 KL 的方向是两个独立选择。

假设两条答案相对参考的对数比分别为 0.4 和 −0.6，取 beta=0.2，
DPO 的判别 logit 为 0.2，偏好概率约 0.55。
若改为同题两条轨迹得分 1 和 0，用总体标准差算的优势为 +1、−1。
前者仅需静态对和参考分数，后者要记录真实采样版本，数值相似不能互换标签。

## 实现

```python
import torch
from torch.nn import functional as F

def nll(logp, mask):
    # [B,T] 仅助手目标位置进入分母
    return -logp[mask].mean()

def preference(current, reference, beta):
    correction = current - reference
    margin = correction[:, 0] - correction[:, 1]
    return -F.logsigmoid(beta * margin).mean()

def centered(rewards):
    mean = rewards.mean(-1, keepdim=True)
    std = rewards.std(-1, correction=0, keepdim=True)
    return (rewards - mean) / std.clamp_min(1e-6)

logp = torch.tensor([[-2., -1., -.5]])
assistant = torch.tensor([[False, True, True]])
assert nll(logp, assistant) == .75
current = torch.tensor([[-2.6, -3.6]])
reference = torch.tensor([[-3., -3.]])
loss = preference(current, reference, .2)
expected = -torch.sigmoid(torch.tensor(.2)).log()
torch.testing.assert_close(loss, expected)
rewards = torch.tensor([[1., 0.], [0., 0.]])
adv = centered(rewards)
torch.testing.assert_close(adv[0], torch.tensor([1., -1.]))
assert not adv[1].any()
print(loss.item(), adv.tolist())
```

- 将动作掩码和轨迹版本一起保存，训练前验证标签来源。
- 分开统计格式可解析率与可解析样本中的答案正确率。
- 比较训练配方时固定独立评价器和解码预算，保留原始逐题结果。

示例的三个标量对应不同分布与分母，不能把数值大小直接排序来选择训练目标。把策略版本和真实有效动作数记在结果旁，才能在相同配方内比较两次更新。

## 近期模型

DeepSeek-R1 从 V3-Base 出发，冷启动示范后进行推理强化学习，
还包含后续数据筛选与训练阶段；R1-Zero 是另一条实验路径。
不能把一个检查点的流程推广到整个 V3 系列。
[DeepSeek-R1 报告](https://arxiv.org/abs/2501.12948)

On-policy distillation 在学生实际访问的状态上查询教师，
有助于覆盖学生自己的失误；不同公开模型是否采用、如何混合监督数据要看训练报告。
Agentic RL 的工具返回、采样温度与停止条件都能改变轨迹分布。
对照 [[inference-engines|推理端]] 与 [[distributed-parallelism|训练端]] 的 token、掩码、权重版本和 logprob，再诊断奖励曲线。

沿 [[sft-data-rft|冷启动]]、[[peft-lora-qlora|低秩适配]]、[[rlhf-ppo-gae|PPO]]、[[dpo-preference-opt|DPO]]、[[grpo-dapo-rlvr|组内优势]]、[[on-policy-distillation|在线蒸馏]] 和 [[agentic-rl-infra|工具轨迹]] 检查每段数据来源。
[[2501.12948|R1]] 的小模型轨迹蒸馏也可作为离线监督的对照。

## 常见误解

- **误区：LoRA 与强化学习必须二选一。**　**回答要点：**LoRA 是参数化方式，可以与 SFT 或 RL 一起使用。分别回答哪些参数动与什么梯度驱动它们。
- **误区：偏好对无需核对提示词。**　**回答要点：**DPO 无需在线奖励模型，但仍依赖偏好数据质量。只有同一任务条件下的胜负才有对应解释。
- **误区：组内全错仍有强信号。**　**回答要点：**GRPO 省去 critic，组内采样和长轨迹仍消耗显存与算力。算均值和方差，看是否还存在相对排序。
- **误区：RFT 等价于在线 RL。**　**回答要点：**写出筛选后的监督目标和在线采样策略。
- **误区：训练奖励决定模型能否发布。**　**回答要点：**可验证奖励只覆盖验证器能检查的行为，测试通过未必意味着推理可靠。比较独立题集上正确率、格式遵从和失败类型。
