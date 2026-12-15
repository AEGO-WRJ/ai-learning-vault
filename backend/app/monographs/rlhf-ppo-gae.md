## 直觉示例

两份客服答复都答对了问题，标注者更喜欢简洁的一份。
奖励模型能学到这对答案的排序，但它不知道“回答到第三个词时，还值得期待多少回报”。
Critic 预测这个前缀的价值，让策略更新能区分意外收获和本来就容易的题。

模型在两个词后给出错误答案，奖励模型只在结尾扣一分。
若简单把负分平摊，可能把合理的开头也当成错误。
价值函数估计“走到这里按旧策略继续通常能拿多少分”，优势比较实际结果与这个条件预期。
先用短轨迹手算每步残差和优势，再查看哪一步的动作概率应升或降；只看整批损失的正负不足以判断。

## 原理

### 问题根源与演进脉络

偏好标注提供同题两个回答的相对次序，奖励模型将这种次序拟合成标量。
策略不断追逐该分数后会访问标注者少见的表达，固定评委的偏差可能被持续放大。
PPO 保留行为概率，在近期轨迹上多次优化时限制有利方向的过大更新；参考策略提供不同的锚点，防止长期偏离起始语言模型。

在生成经过温度或截断采样时，行为概率应与产生轨迹的分布相符合。
若旧概率记录为未截断 softmax，而实际只采前几个候选，比率从第一轮就不可信。
先检查冻结权重的比率分布是否接近一，再启动多轮更新。

### 核心机制逐层剖析

把生成过程整理成 [B,T] 的旧概率、当前概率、参考概率、奖励、价值和动作掩码。
GAE 逆时递推，真正终止时切断自举；因时间上限截断是否自举取决于任务定义。
critic 回归回报目标，actor 使用停止梯度的优势；多次更新应保留同一份旧概率。
若工具输出占有中间位置，须按真正的决策时间步建立转移，不能把环境词当成策略选择。

Bradley–Terry 假设偏好概率由两个分数之差决定：$L_{RM}=-\log\sigma(r_w-r_l)$。
同题加同一常数不会改变排序。
在线优化可能放大 RM 对长度和语气的偏好，出现 reward hacking。
保留人工评测、长度分桶和规则验证，检查最大奖励样本。

### 工程对比与选型权衡

|角色|在相同轨迹上做什么|何时更新|核验与选择|
|---|---|---|---|
|Actor / old policy|采样动作、保存行为 logprob，重算当前 logprob|actor 按 PPO 更新；旧概率留档|行为策略作为裁剪分母留快照|
|Reference|同一前缀上给参考 logprob|本轮保持冻结，作为 KL 锚点|长期参考负责偏移惩罚|
|Reward model|通常给完整回答一个标量|偏好对训练后在策略阶段冻结|终局得分不自动解释每个词|
|Critic|预测逐前缀价值，拟合回报|与 actor 分别优化，可共享部分表示|反向计算优势时区分终止和截断|

## 公式

逐步奖励可含 $-\beta(\log\pi_{\rm old}-\log\pi_{\rm ref})$ 的采样估计，终局再加 RM 分数。
KL 也可显式作损失正则，系数与估计口径要记录，避免重复扣罚。
令 $d_t$ 表示真正终止：
$$
\delta_t=r_t+\gamma(1-d_t)V_{t+1}-V_t,\qquad
\hat A_t=\delta_t+\gamma\lambda(1-d_t)\hat A_{t+1}.
$$
$\gamma$ 折扣未来，$\lambda$ 控制多步残差的权重。小 $\lambda$ 更依赖价值估计，大 $\lambda$ 更依赖采样回报。时间上限截断与任务终止的 bootstrap 处理取决于任务定义。
$$
\rho_t=\exp(\log\pi_\theta-\log\pi_{\rm old}),\quad
J=\mathbb E[\min(\rho_t\hat A_t,\operatorname{clip}(\rho_t,1-\epsilon,1+\epsilon)\hat A_t)].
$$
取 $\epsilon=0.2$。
当 $A=1,\rho=1.4$，目标封顶 1.2；当 $A=-1,\rho=1.4$，较差的值 −1.4 仍参与梯度，继续惩罚错误方向。
若只使用裁剪项，这个纠错梯度也会消失。

取两步奖励 (0,1)、价值 (0.4,0.6)、终止价值为零，折扣为 1，lambda 为 0.5。
第二步残差为 0.4，第一步为 0.2，第一步优势是 0.4。
若把第二步错误自举为 0.6，就会抬高两个动作的优势。

## 实现

```python
import torch

def advantages(r, v, terminal, gamma, lam):
    # [T]，v 多一个用于自举的末端值
    adv = torch.zeros_like(r)
    carry = torch.tensor(0.)
    for t in reversed(range(len(r))):
        keep = 1 - terminal[t]
        delta = r[t] + gamma * keep * v[t+1] - v[t]
        carry = delta + gamma * lam * keep * carry
        adv[t] = carry
    return adv

def surrogate(ratio, advantage, eps=.2):
    clipped = ratio.clamp(1-eps, 1+eps) * advantage
    return torch.minimum(ratio * advantage, clipped)

r = torch.tensor([0., 1.])
v = torch.tensor([.4, .6, 9.])
terminal = torch.tensor([0., 1.])
adv = advantages(r, v, terminal, 1., .5)
torch.testing.assert_close(adv, torch.tensor([.4, .4]))
ratio = torch.tensor([1.4, 1.4], requires_grad=True)
signed = torch.tensor([1., -1.])
objective = surrogate(ratio, signed)
torch.testing.assert_close(objective, torch.tensor([1.2, -1.4]))
objective.sum().backward()
torch.testing.assert_close(ratio.grad, torch.tensor([0., -1.]))
assert not adv.requires_grad
print(adv.tolist(), objective.tolist())
```

- 缓存行为 logprob、终止位和参考版本，避免重复计算时换模板。
- 在 FP32 下求 logratio 再指数化并监控尾部。
- 分别报告奖励、KL、价值误差和独立评测，定位奖励器偏差。

## 近期模型

InstructGPT 的 SFT、比较数据训练 RM、PPO 优化给出了经典路径。
[[2305.18290|DPO]] 在固定偏好对上解析消去 RM；[[grpo-dapo-rlvr|GRPO]] 保留近期采样，用同题组内基线省去单独的 critic 权重、优化器和价值前向。
仍需核算 rollout 与策略更新的资源。
[InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347)

[[2501.12948|DeepSeek-R1]] 采用组内相对奖励，说明有可验证回报时可以选择不同基线。
用 verl 或 OpenRLHF 复现 PPO 时固定终止掩码及参考 KL 放置位置，再比较策略更新与 rollout 的资源利用率。

## 常见误解

- **误区：旧策略等于长期参考。**　**回答要点：**旧策略与参考策略服务不同目的，即使起点相同也可能迅速分离。按采样版本、参考版本分别写出两个 logprob 差。
- **误区：RM 和 critic 可以直接交换。**　**回答要点：**Critic 估计条件回报，RM 学偏好排序，两者的训练标签不同。列训练标签，区分偏好次序与条件回报。
- **误区：clip 就保证硬 KL 界。**　**回答要点：**PPO 裁剪构造悲观代理目标，不能保证每个参数更新都满足硬 KL 上界。指出裁剪只约束代理目标的有利方向。
- **误区：单轨迹 KL 项一定非负。**　**回答要点：**样本对数比可以为负，分布期望才有非负性。
- **误区：终止和截断总是等价。**　**回答要点：**检查末步价值能否从真正的后继状态自举。
