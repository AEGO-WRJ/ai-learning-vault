const select = selector => document.querySelector(selector)
const root = document.documentElement
const theme = select('#theme')

function labelTheme() {
  theme.title = root.dataset.theme === 'dark' ? '切换浅色主题' : '切换深色主题'
  theme.setAttribute('aria-label', theme.title)
}
labelTheme()
theme.addEventListener('click', () => {
  root.dataset.theme = root.dataset.theme === 'dark' ? 'light' : 'dark'
  labelTheme()
  try { localStorage.setItem('vault-theme', root.dataset.theme) } catch {}
})

// Direct previews of site/index.html use the same assets as the Pages assembly.
function media(path) {
  if (!/\/site\/(index\.html)?$/.test(location.pathname)) return path
  return path.replace('./media/diagrams/', '../frontend/public/diagrams/')
    .replace('./media/', '../assets/')
}
for (const image of document.querySelectorAll('img[data-media]')) {
  image.src = media(image.dataset.media)
}
const icon = document.createElement('link')
icon.rel = 'icon'
icon.href = select('.brand img').src
document.head.append(icon)

function showScreen() {
  const screen = select('input[name="screen"]:checked')
  for (const label of document.querySelectorAll('.screens label')) {
    label.classList.toggle('active', label.querySelector('input') === screen)
  }
  const image = select('#screenshot')
  image.src = media(screen.dataset.media)
  image.alt = '研习手记桌面版 · ' + screen.labels[0].textContent.trim()
  select('#route').textContent = screen.dataset.route
  select('#caption').textContent = screen.dataset.caption
}
select('.screens').addEventListener('change', showScreen)
showScreen()

const dialog = select('dialog')
const viewport = select('.viewport')
function enlarge(image) {
  select('#image-title').textContent = image.alt.replace(/^放大/, '')
  const original = select('dialog img')
  original.alt = image.alt
  original.src = image.src
  viewport.classList.remove('actual')
  dialog.showModal()
  viewport.scrollTo(0, 0)
}
select('#enlarge').addEventListener('click', () => enlarge(select('#screenshot')))
for (const button of document.querySelectorAll('.zoom')) {
  button.addEventListener('click', () => enlarge(button.querySelector('img')))
}
select('.viewport button').addEventListener('click', () => viewport.classList.toggle('actual'))
select('#close').addEventListener('click', () => dialog.close())
dialog.addEventListener('click', event => {
  if (event.target === dialog) dialog.close()
})

// Ordered BRANCH_SECTIONS from taxonomy.py with representative titles from catalog.py.
// Papers and the Thor project have no subtopics, so show scope and study questions.
const topics = [
  ['模型架构与核心机制', [
    ["A. 基础骨架与归一化", "Transformer 骨架、Pre-Norm / RMSNorm 与 SwiGLU"],
    ["B. 注意力与长上下文机制", "Attention 演进：MHA → MQA → GQA → MLA 与稀疏注意力"],
    ["C. 稀疏专家与扩展定律", "MoE 架构全景：路由、无辅助损失负载均衡与共享专家"],
    ["D. 生成目标与旗舰架构演化", "训练目标演进：Next-Token Prediction、MTP 与双向掩码"]
  ]],
  ['多模态与 VLA 架构', [
    ["A. 视觉编码与高分辨率输入", "视觉编码器演进：ViT、CLIP、SigLIP 与原生分辨率 NaViT"],
    ["B. 多模态位置编码与 Token 压缩", "多模态位置编码：2D-RoPE、MRoPE 与 Interleaved MRoPE"],
    ["C. 统一多模态与幻觉治理", "统一多模态架构：自回归理解 vs 扩散生成（Discrete / Continuous / Transfusion）"],
    ["D. 具身智能与 VLA 动作策略", "具身 VLA 架构全景：离散动作 Token、ACT 分块与 Diffusion / Flow Matching（π0）"]
  ]],
  ['推理系统与底层加速', [
    ["A. 硬件与底层访存", "GPU 显存层次、Roofline 模型与算子融合"],
    ["B. 注意力与 KV 显存核心", "Transformer KV Cache 与 Prefill / Decode 瓶颈"],
    ["C. 模型压缩与解码加速", "大模型量化全景：AWQ / GPTQ / SmoothQuant 与 FP8 / W4A16 / W8A8"],
    ["D. 服务引擎与集群调度", "大模型推理框架：vLLM 与 SGLang 核心架构对比"],
    ["E. 编译优化与边缘具身部署", "推理编译与部署栈：TensorRT-LLM / torch.compile 与 CUDA Graph"]
  ]],
  ['分布式计算与训练', [
    ["A. 互联拓扑与集合通信原语", "集合通信原语与集群拓扑：AllReduce / AllGather / ReduceScatter / All-to-All"],
    ["B. 数据并行、ZeRO/FSDP 与张量/序列并行", "ZeRO-1/2/3 与 FSDP2：状态分片、AllGather 预取与显存账本"],
    ["C. 流水线调度与 MoE 专家并行", "流水线并行演进：GPipe、1F1B、Interleaved 1F1B 与 DualPipe 零气泡"],
    ["D. 长上下文并行与混合精度训练", "超长上下文并行（CP）：Ring Attention 与 DeepSpeed Ulysses 对比"]
  ]],
  ['后训练与对齐', [
    ["A. 后训练全景、SFT 与参数高效微调", "后训练全景：SFT / PEFT (LoRA) 与 RL 对齐（PPO / DPO / GRPO / OPD）"],
    ["B. 奖励建模与偏好优化（RLHF / PPO / DPO）", "经典 RLHF、奖励模型与 PPO / GAE 原理解析"],
    ["C. 可验证强化学习与在线蒸馏（GRPO / OPD）", "GRPO、DAPO 与可验证奖励强化学习（RLVR）"],
    ["D. Agentic RL、工具调用与训推一致性", "Agentic RL、多轮工具调用训练与训推不一致（Train-Inference Mismatch）"]
  ]],
  ['经典论文与模型演化线', [
    ["1706.03762 · 论文精读", "Attention Is All You Need"],
    ["2205.14135 · 论文精读", "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"],
    ["2309.06180 · 论文精读", "Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)"],
    ["2406.09246 · 仅摘要", "OpenVLA"]
  ]],
  ['个人项目与实战', [
    ["教学项目", "Thor 六帧推理共享内存优化"],
    ["待学问题", "如何避免生产者覆盖尚未读完的帧？"],
    ["实验设计", "如何设计单步拷贝计时实验？"],
    ["测量边界", "现有材料缺少单项计时，不能将端到端差值归因于共享内存拷贝。"]
  ]]
]

function showBranch(rows, activeLabel) {
  for (const el of document.querySelectorAll('#branches label')) {
    el.classList.toggle('active', el === activeLabel)
  }
  const list = document.createElement('dl')
  for (const [section, title] of rows) {
    const term = document.createElement('dt')
    const detail = document.createElement('dd')
    term.textContent = section
    detail.textContent = title
    list.append(term, detail)
  }
  select('#contents').replaceChildren(list)
}
let firstBranchLabel
for (const [branch, rows] of topics) {
  const label = document.createElement('label')
  const input = document.createElement('input')
  input.type = 'radio'
  input.name = 'branch'
  input.checked = branch === topics[0][0]
  if (input.checked) firstBranchLabel = label
  input.addEventListener('change', () => showBranch(rows, label))
  label.append(input, branch)
  select('#branches').append(label)
}
showBranch(topics[0][1], firstBranchLabel)

let resetCopy
select('#copy').addEventListener('click', async () => {
  const code = select('#commands')
  const status = select('#copy span')
  clearTimeout(resetCopy)
  try {
    await navigator.clipboard.writeText(code.textContent)
    status.textContent = '已复制'
  } catch {
    const range = document.createRange()
    range.selectNodeContents(code)
    const selection = window.getSelection()
    selection.removeAllRanges()
    selection.addRange(range)
    status.textContent = '已选中，请手动复制'
  }
  resetCopy = setTimeout(() => { status.textContent = '复制命令' }, 3000)
})
