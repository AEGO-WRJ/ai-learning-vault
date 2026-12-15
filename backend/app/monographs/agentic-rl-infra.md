## 直觉示例

模型查订单，
第一轮请求缺少日期，
工具返回参数错误；第二轮补齐参数，最终找到正确记录。
只存最终答案会丢掉有价值的纠错动作。
把工具报错也当作模型生成的 token，
又会让更新错误地奖励模型“编写报错”。

学生发出查询后，工具返回三十个词，学生再用两个词给出答案。
若把三十个观察词都当作动作，策略优化会奖励模型“生成”它从未决定过的返回值；若把它们从上下文删掉，答案概率又基于错误状态。
给每个词保留来源、版本和有效动作位，并从完成的工具事件重建一次轨迹，能发现这两类方向相反的错误。

## 原理

### 问题根源与演进脉络

在线训练的采样引擎重吞吐、训练引擎重反向精度，两端即使加载同一权重也可能使用不同算子和并行归约。
多轮任务还引入环境超时、外部状态以及策略版本切换。
若只从最终答案判断好坏，模型可能通过反复调用容易成功的工具积累过程分。
用终局任务、调用成本和无效循环三个维度交叉评估，才能判断过程奖励是否有益。

校验可从一个固定查询开始，比较工具调用前、收到返回后、第二次回答前三个决策点的分布。
若只有返回后才出现差异，先核对工具文本模板与截断位置，再去调查底层 FP8 舍入或路由选择。

### 核心机制逐层剖析

把环境返回视为状态转移，助手参数序列视为动作，在同版本上先比较不做任何更新时两端的逐词 logprob。
差异大时逐一固定聊天模板、停止条件、采样变换、精度和 MoE 专家索引。
重要性修正只对行为有支持的动作有效；若常用高权重样本只剩一两个，应先定位分布差异。
路由回放用采样时记录的选择约束训练端专家路径，仍要看路由权重和其余算子的误差。
异步更新在所有权重分片就绪后再切换版本，避免一条轨迹混用两套参数。

控制器负责协调 rollout、评分、训练与更新；混合部署可在同一组 GPU 分时运行，异步部署则需处理策略滞后。

### 工程对比与选型权衡

|组件|保存的数据|验收方式|核验与选择|
|---|---|---|---|
|vLLM / SGLang rollout|token ID、行为 logprob、有效动作掩码、权重版本|固定输入对比同版本训练端 logprob|对齐模板、温度及停止条件|
|工具环境 / sandbox|结构化参数、返回值、终止原因、沙箱快照|区分超时、参数无效与任务完成|保留真实返回与失败类型|
|奖励器|每轮过程分与终局结果|检查是否能靠重复调用累积分数|防止靠反复合法调用刷过程分|
|FSDP / Megatron trainer|当前策略概率、梯度、可选路由记录|统计有效样本量、比率尾部及路由一致率|检查权重版本及概率比尾部|
|权重传输|版本号、分片布局、完成事件|同机可用 IPC，跨设备可用 NCCL，确认所有分片后切换|保证全组同步完成再原子切换|

## 公式

即使权重版本相同，BF16 / FP8 舍入、规约顺序、不同算子和采样变换也可能产生不同概率。
MoE 边界附近两个专家打分接近时，微小差异能翻转 Top-K。
记实际行为分布为 $\mu$、同版本训练端为 $\pi_{\rm old}$、更新后为 $\pi_\theta$：
$$
\frac{\pi_\theta(a|s)}{\mu(a|s)}
=\frac{\pi_\theta(a|s)}{\pi_{\rm old}(a|s)}
 \frac{\pi_{\rm old}(a|s)}{\mu(a|s)}.
$$
前项是 PPO 更新比，后项是采样引擎校正比。
截断极端比值可控制方差，也会引入偏差。
若行为使用 top-p 截断而目标在其支持集外仍有质量，重加权无法恢复从未采到的动作。
多轮连乘的方差更大，逐 token 裁剪也不等同于整轨迹无偏估计。

若动作在行为端概率为 0.2，同版本训练端为 0.25，更新后为 0.3，校正因子是 1.25，更新因子是 1.2，乘积 1.5。
工具返回即使概率极低也不计入该比值。
把每步比值连乘后少数轨迹可能独占权重，可用权重和平方除以平方和估计有效样本数。

## 实现

```python
import torch

def effective_size(w):
    return w.sum().square() / w.square().sum()

# [T] 同一记录前缀上回放，工具返回不计入动作比
role = ["assistant", "tool", "assistant", "tool"]
mu = torch.tensor([.2, .01, .4, .01])
old = torch.tensor([.25, .02, .35, .02])
current = torch.tensor([.3, .5, .4, .5])
action = torch.tensor([r == "assistant" for r in role])
behavior = mu[action].log()
reference = old[action].log()
actor = current[action].log()
correction = (reference - behavior).exp()
update = (actor - reference).exp()
ratio = correction * update
torch.testing.assert_close(ratio, current[action]/mu[action])
torch.testing.assert_close(ratio, torch.tensor([1.5, 1.]))
clipped = ratio.clamp(max=1.2)
assert effective_size(clipped) > effective_size(ratio)
assert clipped.mean() < ratio.mean()

rollout_gate = torch.tensor([1., 1.001, .2])
train_gate = torch.tensor([1.002, 1., .2])
chosen = rollout_gate.argmax()
assert chosen != train_gate.argmax()
replayed = train_gate[chosen]
assert replayed < train_gate.max()
print(ratio.tolist(), effective_size(ratio).item())
```

- 按版本缓存旧行为概率，避免用更新后的模型替代历史。
- 保留终止、超时和用户取消三种不同状态。
- 跟踪策略滞后、重要性权重有效样本量与实际外部调用时延。

## 近期模型

verl 的混合控制器与 OpenRLHF 的分布式角色调度可用来对照 [[inference-engines|采样端]] 与 [[distributed-parallelism|训练端]] 的资源分工。
Kimi K2 报告真实与合成环境中的联合 RL；GLM-4.5 报告面向推理、编码与 agent 的后训练。
[[2501.12948|DeepSeek-R1]] 提供可验证结果奖励的参照，具体模型是否使用某项路由回放需另查公开配置。
[verl](https://github.com/verl-project/verl) · [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) · [Kimi K2](https://arxiv.org/abs/2507.20534) · [GLM-4.5](https://arxiv.org/abs/2508.06471)

用 [[on-policy-distillation|学生前缀蒸馏]] 复用相同轨迹服务时，教师只负责在记录的环境状态上打分。
比较几套开源框架应单列等待外部工具与等待参数同步两类空闲。

## 常见误解

- **误区：同权重必有相同概率。**　**回答要点：**同一权重文件不能保证训练与采样引擎产生逐 token 相同的 logprob。冻结更新，在同一前缀复算两个引擎的 logprob。
- **误区：工具输出也要当作行动。**　**回答要点：**工具返回可参与注意力，却不应作为策略采样动作进入重要性比。按来源画状态、动作与下一状态的边界。
- **误区：裁剪比值没有偏差。**　**回答要点：**比率裁剪降低离群权重影响，同时改变估计目标；必须同时报告截断比例。明确截断去掉了多少质量及哪类轨迹权重最大。
- **误区：路由回放能消除全部误差。**　**回答要点：**Routing replay 只约束专家选择，精度差、模板差、版本滞后仍需分别排查。固定专家选择后继续比较精度和采样变换。
- **误区：增加过程奖励总能提效。**　**回答要点：**构造重复工具调用的反例并检查奖励与成本。
