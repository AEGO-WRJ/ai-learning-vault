"""Curated teaching material. Manuscripts hold long-form prose; tables hold editorial metadata."""

from pathlib import Path
import re

MANUSCRIPTS = Path(__file__).with_name("monographs")


def manuscript(key):
    return (MANUSCRIPTS / f"{key}.md").read_text(encoding="utf-8")


def sections(text):
    parts = re.split(r"^## (.+)\n", text, flags=re.MULTILINE)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}


def concept_fields(key):
    chapter = sections(manuscript(key))
    return dict(
        intuition_example=chapter["直觉示例"], principles_md=chapter["原理"],
        formulas_md=chapter["公式"], implementation_md=chapter["实现"], recent_models_md=chapter["近期模型"],
        misconceptions=[line.removeprefix("- ") for line in chapter["常见误解"].splitlines() if line.strip()],
    )


CONCEPTS = {
    "architecture": {
        "transformer-norm-ffn": dict(
            title="Transformer 骨架、Pre-Norm / RMSNorm 与 SwiGLU",
            summary="沿残差路径追踪梯度，推导 RMSNorm 与门控 FFN 的尺度、参数量和通信边界。",
            tags=["模型架构"],
            subtopic_id="arch-blocks", order=1, diagram_id="transformer-norm-ffn",
            related_entry_ids=["gpu-memory-roofline"],
            related_paper_ids=["1706.03762"],
            related_practice_ids=["gemm"],
        ),
        "positional-encoding-rope": dict(
            title="位置编码演进：绝对位置、RoPE、YaRN 与长度外推",
            summary="从二维旋转推导相对位置点积，检查长上下文频率缩放与增量解码的缓存一致性。",
            tags=["模型架构"],
            subtopic_id="arch-blocks", order=2, diagram_id="positional-encoding-rope",
            related_entry_ids=["attention-evolution"],
            related_paper_ids=["1706.03762", "2104.09864"],
            related_practice_ids=["attention"],
        ),
        "attention-evolution": dict(
            title="Attention 演进：MHA → MQA → GQA → MLA 与稀疏注意力",
            summary="按查询头、KV 组和联合潜变量分别核算缓存，验证 MLA 权重吸收的等价条件。",
            tags=["模型架构"],
            subtopic_id="arch-attention", order=3, diagram_id="attention-evolution",
            related_entry_ids=["kv-cache", "softmax-concept", "inference-engines", "transformer-norm-ffn", "positional-encoding-rope", "linear-hybrid-attention", "moe-architecture", "scaling-laws", "mtp-and-objectives", "frontier-llm-architectures"],
            related_paper_ids=["2205.14135", "2309.06180", "1706.03762", "2104.09864", "2405.04434"],
            related_practice_ids=["attention", "softmax"],
        ),
        "linear-hybrid-attention": dict(
            title="线性注意力与混合架构：Mamba / Gated DeltaNet 与交错设计",
            summary="以重复键覆盖实验比较显式历史与递归状态，核算混合层的内存与检索代价。",
            tags=["模型架构"],
            subtopic_id="arch-attention", order=4, diagram_id="linear-hybrid-attention",
            related_entry_ids=["kv-cache", "inference-engines"],
            related_paper_ids=[],
            related_practice_ids=["attention"],
        ),
        "moe-architecture": dict(
            title="MoE 架构全景：路由、无辅助损失负载均衡与共享专家",
            summary="沿一个 token 的专家选择、派发和合并，区分激活计算、权重驻留与负载拖尾。",
            tags=["模型架构"],
            subtopic_id="arch-moe-scaling", order=5, diagram_id="moe-architecture",
            related_entry_ids=["distributed-parallelism", "frontier-llm-architectures"],
            related_paper_ids=["2405.04434"],
            related_practice_ids=["gemm"],
        ),
        "scaling-laws": dict(
            title="Scaling Law：Chinchilla 计算最优与推理期 Test-Time Scaling",
            summary="用等计算量曲线和调用成本盈亏点，区分预训练最优、部署最优与推理预算。",
            tags=["模型架构"],
            subtopic_id="arch-moe-scaling", order=6, diagram_id="scaling-laws",
            related_entry_ids=["post-training-sft-rl", "pd-disaggregation"],
            related_paper_ids=[],
            related_practice_ids=["gemm"],
        ),
        "mtp-and-objectives": dict(
            title="训练目标演进：Next-Token Prediction、MTP 与双向掩码",
            summary="用八词序列逐层对齐监督标签，区分未来词训练、教师强制与推理草稿验证。",
            tags=["模型架构"],
            subtopic_id="arch-frontier", order=7, diagram_id="mtp-and-objectives",
            related_entry_ids=["speculative-decoding", "vlm-vision-bridge", "inference-engines"],
            related_paper_ids=[],
            related_practice_ids=["attention"],
        ),
        "frontier-llm-architectures": dict(
            title="旗舰基座架构横向拆解：DeepSeek / Qwen / Kimi / GLM / Llama",
            summary="从具体检查点逐层读出注意力、路由和状态形状，建立可复核的显存对照账本。",
            tags=["模型架构"],
            subtopic_id="arch-frontier", order=8, diagram_id="frontier-llm-architectures",
            related_entry_ids=["transformer-norm-ffn", "positional-encoding-rope", "attention-evolution", "linear-hybrid-attention", "moe-architecture", "scaling-laws", "mtp-and-objectives", "gpu-memory-roofline", "softmax-concept", "flash-attention-kernels", "kv-cache", "llm-quantization", "speculative-decoding", "inference-engines", "pd-disaggregation", "tensorrt-graph-compile", "ipc"],
            related_paper_ids=["2405.04434"],
            related_practice_ids=["attention"],
        ),
    },
    "multimodal-vla": {
        "vit-siglip-encoders": dict(
            title="视觉编码器演进：ViT、CLIP、SigLIP 与原生分辨率 NaViT",
            summary="按图追踪从 patch 投影到图文匹配的信号，用隔离实验检查原生分辨率 packing。",
            tags=["多模态", "VLA"],
            subtopic_id="vlm-vision", order=1, diagram_id="vit-siglip-encoders",
            related_entry_ids=["vlm-vision-bridge"],
            related_paper_ids=["2409.12191", "2406.09246", "2010.11929"],
            related_practice_ids=[],
        ),
        "vlm-vision-bridge": dict(
            title="多模态视觉接入：动态分辨率、PatchMerger 与 MLP vs Q-Former",
            summary="从单据网格核对四邻居重排、切片坐标和视觉占位数量，区分视觉与语言侧成本。",
            tags=["多模态", "VLA"],
            subtopic_id="vlm-vision", order=2, diagram_id="vlm-vision-bridge",
            related_entry_ids=["kv-cache", "attention-evolution", "thor", "vit-siglip-encoders", "multimodal-mrope", "visual-token-compression", "vlm-hallucination-grounding", "unified-multimodal-models", "vla-action-heads", "vla-edge-deployment"],
            related_paper_ids=["2406.09246", "2304.13705", "2409.12191"],
            related_practice_ids=[],
        ),
        "multimodal-mrope": dict(
            title="多模态位置编码：2D-RoPE、MRoPE 与 Interleaved MRoPE",
            summary="从相对点积验证三轴旋转，核对视频时间刻度与增量解码的缓存位置。",
            tags=["多模态", "VLA"],
            subtopic_id="vlm-alignment", order=3, diagram_id="multimodal-mrope",
            related_entry_ids=["positional-encoding-rope", "visual-token-compression"],
            related_paper_ids=["2409.12191"],
            related_practice_ids=[],
        ),
        "visual-token-compression": dict(
            title="视觉 Token 压缩、长视频与文档 OCR 瓶颈优化",
            summary="给 1080p 视频逐层核算视觉位置和 KV 容量，用短暂事件与小字号衡量压缩损失。",
            tags=["多模态", "VLA"],
            subtopic_id="vlm-alignment", order=4, diagram_id="visual-token-compression",
            related_entry_ids=["vlm-vision-bridge", "kv-cache", "vlm-hallucination-grounding"],
            related_paper_ids=["2409.12191"],
            related_practice_ids=[],
        ),
        "unified-multimodal-models": dict(
            title="统一多模态架构：自回归理解 vs 扩散生成（Discrete / Continuous / Transfusion）",
            summary="从图像码本与连续潜变量出发，比较跨块因果性、模态损失及生成成本。",
            tags=["多模态", "VLA"],
            subtopic_id="vlm-unified", order=5, diagram_id="unified-multimodal-models",
            related_entry_ids=["vla-action-heads", "vlm-hallucination-grounding"],
            related_paper_ids=[],
            related_practice_ids=[],
        ),
        "vlm-hallucination-grounding": dict(
            title="多模态幻觉成因、视觉锚定（Grounding）与 Think-with-Images",
            summary="用原图裁剪、反事实换图和风险覆盖曲线区分视觉缺证与语言猜测。",
            tags=["多模态", "VLA"],
            subtopic_id="vlm-unified", order=6, diagram_id="vlm-hallucination-grounding",
            related_entry_ids=["visual-token-compression"],
            related_paper_ids=["2409.12191"],
            related_practice_ids=[],
        ),
        "vla-action-heads": dict(
            title="具身 VLA 架构全景：离散动作 Token、ACT 分块与 Diffusion / Flow Matching（π0）",
            summary="比较离散、潜变量和流匹配动作头，核对块内轨迹一致性与执行前缀。",
            tags=["多模态", "VLA"],
            subtopic_id="embodied-vla", order=7, diagram_id="vla-action-heads",
            related_entry_ids=["vla-edge-deployment"],
            related_paper_ids=["2406.09246", "2304.13705", "2410.24164"],
            related_practice_ids=[],
        ),
        "vla-edge-deployment": dict(
            title="具身真机推理延迟预算：视觉频率、双系统快慢控与边缘零拷贝部署",
            summary="沿曝光、出块和执行时间线核算观测年龄、动作有效期和共享缓冲峰值。",
            tags=["多模态", "VLA"],
            subtopic_id="embodied-vla", order=8, diagram_id="vla-edge-deployment",
            related_entry_ids=["ipc", "tensorrt-graph-compile", "llm-quantization", "thor"],
            related_paper_ids=["2410.24164"],
            related_practice_ids=[],
        ),
    },
    "inference": {
        "gpu-memory-roofline": dict(
            title="GPU 显存层次、Roofline 模型与算子融合",
            summary="用矩阵形状估算算力与访存下界，再从实测计数区分权重复用、带宽和发射瓶颈。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="hardware-memory", order=1, diagram_id="gpu-roofline",
            related_entry_ids=["softmax-concept", "kv-cache", "flash-attention-kernels", "tensorrt-graph-compile"],
            related_paper_ids=["2205.14135", "2306.00978"],
            related_practice_ids=["gemm", "softmax"],
        ),
        "softmax-concept": dict(
            title="数值稳定 Softmax 与 Online Softmax",
            summary="从溢出的三项 logits 推到稳定归约，验证不同分块顺序下的概率质量与加权输出。",
            tags=["系统原理", "推理算子"],
            subtopic_id="hardware-memory", order=2, diagram_id="online-softmax",
            related_project_ids=["thor"],
            related_practice_ids=["softmax", "attention"],
            related_paper_ids=["2205.14135"],
            related_entry_ids=["kv-cache", "gpu-memory-roofline", "flash-attention-kernels"],
        ),
        "kv-cache": dict(
            title="Transformer KV Cache 与 Prefill / Decode 瓶颈",
            summary="推导不同头布局的 KV Cache 字节数，验证逐步解码与完整因果前向的一致性。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="attention-kv", order=3, diagram_id="kv-cache-flow",
            related_project_ids=[],
            related_practice_ids=["attention", "gemm"],
            related_paper_ids=["2205.14135", "2309.06180", "2312.07104", "2306.00978", "2211.17192", "2401.09670"],
            related_entry_ids=["inference-engines", "distributed-parallelism", "softmax-concept", "llm-quantization", "speculative-decoding", "pd-disaggregation", "gpu-memory-roofline", "flash-attention-kernels"],
        ),
        "flash-attention-kernels": dict(
            title="FlashAttention 家族（v1 / v2 / v3）与 FlashDecoding / FlashMLA 算子演进",
            summary="从片上分块到跨段归约，对比预填充和解码的并行轴、临时存储与精度边界。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="attention-kv", order=4, diagram_id="flash-attention-evo",
            related_entry_ids=["softmax-concept", "kv-cache", "attention-evolution", "gpu-memory-roofline"],
            related_paper_ids=["2205.14135"],
            related_practice_ids=["attention", "softmax"],
        ),
        "llm-quantization": dict(
            title="大模型量化全景：AWQ / GPTQ / SmoothQuant 与 FP8 / W4A16 / W8A8",
            summary="按权重、激活、尺度与 KV 拆开低比特账本，用真实打包检验误差和存储开销。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="compression-decoding", order=5, diagram_id="llm-quantization",
            related_entry_ids=["kv-cache", "gpu-memory-roofline", "inference-engines"],
            related_paper_ids=["2306.00978"],
            related_practice_ids=["gemm"],
        ),
        "speculative-decoding": dict(
            title="投机解码（Speculative Decoding）、EAGLE 与 MTP",
            summary="推导接受概率与拒绝后的残差分布，用提交词数和验证成本判断投机解码收益。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="compression-decoding", order=6, diagram_id="speculative-decoding",
            related_entry_ids=["kv-cache", "gpu-memory-roofline", "inference-engines"],
            related_paper_ids=["2211.17192"],
            related_practice_ids=["attention"],
        ),
        "inference-engines": dict(
            title="大模型推理框架：vLLM 与 SGLang 核心架构对比",
            summary="追踪调度、分页和前缀复用各自省下的工作，按首词与逐词时延评估达标吞吐。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="serving-scheduling", order=7, diagram_id="vllm-vs-sglang",
            related_paper_ids=["2309.06180", "2312.07104", "2205.14135", "2211.17192", "2401.09670"],
            related_entry_ids=["kv-cache", "distributed-parallelism", "softmax-concept", "llm-quantization", "speculative-decoding", "pd-disaggregation", "tensorrt-graph-compile"],
            related_project_ids=["thor"],
            related_practice_ids=["attention", "softmax"],
        ),
        "pd-disaggregation": dict(
            title="Prefill-Decode 分离（DistServe / Mooncake）与长上下文服务调度",
            summary="从每层 KV 的形状推到跨池传输下界，在排队、带宽与双阶段时延之间选部署方案。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="serving-scheduling", order=8, diagram_id="pd-disaggregation",
            related_entry_ids=["kv-cache", "inference-engines", "distributed-parallelism"],
            related_paper_ids=["2401.09670", "2309.06180", "2312.07104"],
            related_practice_ids=["attention"],
        ),
        "tensorrt-graph-compile": dict(
            title="推理编译与部署栈：TensorRT-LLM / torch.compile 与 CUDA Graph",
            summary="区分编译融合与 CUDA Graph 回放，用形状桶、静态地址和端到端时序验证部署收益。",
            tags=["推理基础设施", "系统原理"],
            subtopic_id="compile-edge", order=9, diagram_id="compile-cuda-graph",
            related_entry_ids=["gpu-memory-roofline", "inference-engines", "ipc", "thor"],
            related_paper_ids=[],
            related_practice_ids=["gemm"],
        ),
        "ipc": dict(
            title="共享内存与零拷贝 IPC",
            summary="沿 Thor 六帧输入追踪共享内存的所有权，用 memoryview 验证零拷贝读取和回收边界。",
            tags=["系统原理", "IPC"],
            subtopic_id="compile-edge", order=10, diagram_id="shm-zero-copy",
            related_project_ids=["thor"],
            related_practice_ids=["gemm"],
            related_paper_ids=[],
            related_entry_ids=["inference-engines", "tensorrt-graph-compile", "thor"],
        ),
    },
    "distributed": {
        "collective-comms-topology": dict(
            title="集合通信原语与集群拓扑：AllReduce / AllGather / ReduceScatter / All-to-All",
            summary="沿环形归约和专家置换追踪每块数据的所有者，估算有效链路时间。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-comms", order=1, diagram_id="collective-comms-topology",
            related_practice_ids=["gemm"],
            related_entry_ids=["moe-ep-deepep", "zero-fsdp-sharding"],
            related_paper_ids=["2412.19437"],
        ),
        "distributed-parallelism": dict(
            title="分布式计算并行策略：DP / TP / PP / EP / CP",
            summary="在同一设备网格上标出样本、层、通道、专家和位置，定位高频同步与显存峰值。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-comms", order=2, diagram_id="distributed-parallel",
            related_paper_ids=["1909.08053", "2309.06180", "1910.02054", "2310.01889"],
            related_entry_ids=["kv-cache", "inference-engines", "collective-comms-topology", "zero-fsdp-sharding", "megatron-tp-sp", "pipeline-1f1b-dualpipe", "moe-ep-deepep", "context-parallelism-ring", "mixed-precision-fp8-training"],
            related_project_ids=[],
            related_practice_ids=["gemm"],
        ),
        "zero-fsdp-sharding": dict(
            title="ZeRO-1/2/3 与 FSDP2：状态分片、AllGather 预取与显存账本",
            summary="从主权重、梯度和两份矩推导分片容量，按事件重建取参与预取峰值。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-sharding", order=3, diagram_id="zero-fsdp-sharding",
            related_practice_ids=["gemm"],
            related_entry_ids=["megatron-tp-sp"],
            related_paper_ids=["1910.02054"],
        ),
        "megatron-tp-sp": dict(
            title="Megatron-LM 张量并行（TP）与序列并行（SP）深度拆解",
            summary="用两卡等价实验拆解列行投影，核对残差位置分片及通信字节。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-sharding", order=4, diagram_id="megatron-tp-sp",
            related_practice_ids=["gemm"],
            related_entry_ids=["context-parallelism-ring"],
            related_paper_ids=["1909.08053"],
        ),
        "pipeline-1f1b-dualpipe": dict(
            title="流水线并行演进：GPipe、1F1B、Interleaved 1F1B 与 DualPipe 零气泡",
            summary="从依赖时序推导预热与排空气泡，检查延迟权重梯度的时间与显存代价。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-pipeline-moe", order=5, diagram_id="pipeline-1f1b-dualpipe",
            related_practice_ids=["gemm"],
            related_entry_ids=["moe-ep-deepep"],
            related_paper_ids=["2412.19437"],
        ),
        "moe-ep-deepep": dict(
            title="MoE 专家并行（EP）：All-to-All 通信、负载均衡与 DeepEP 重叠",
            summary="跟踪专家分派、逆置换和加权回收，以目的节点与最忙专家解释尾部。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-pipeline-moe", order=6, diagram_id="moe-ep-deepep",
            related_practice_ids=["gemm"],
            related_entry_ids=["pipeline-1f1b-dualpipe", "moe-architecture"],
            related_paper_ids=["2412.19437"],
        ),
        "context-parallelism-ring": dict(
            title="超长上下文并行（CP）：Ring Attention 与 DeepSpeed Ulysses 对比",
            summary="用全局位置与在线 softmax 验证环形注意力，对照头转置的布局与通信条件。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-longctx-precision", order=7, diagram_id="context-parallelism-ring",
            related_practice_ids=["attention"],
            related_entry_ids=["flash-attention-kernels", "megatron-tp-sp"],
            related_paper_ids=["2310.01889", "2412.19437"],
        ),
        "mixed-precision-fp8-training": dict(
            title="混合精度训练：BF16、FP8（E4M3/E5M2）与块缩放数值稳定性",
            summary="从尺度与部分积重建细粒度 FP8 训练账本，验证离群值与全零块的行为。",
            tags=["分布式计算", "系统原理"],
            subtopic_id="dist-longctx-precision", order=8, diagram_id="mixed-precision-fp8-training",
            related_practice_ids=["gemm"],
            related_entry_ids=["zero-fsdp-sharding", "llm-quantization"],
            related_paper_ids=["2412.19437"],
        ),
    },
    "post-training": {
        "post-training-sft-rl": dict(
            title="后训练全景：SFT / PEFT (LoRA) 与 RL 对齐（PPO / DPO / GRPO / OPD）",
            summary="沿示范、偏好对、可验证回报与教师分布，选择合适的后训练目标及评估条件。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-sft-peft", order=1, diagram_id="post-training-pipeline",
            related_entry_ids=["distributed-parallelism", "inference-engines", "attention-evolution", "sft-data-rft", "peft-lora-qlora", "rlhf-ppo-gae", "dpo-preference-opt", "grpo-dapo-rlvr", "on-policy-distillation", "agentic-rl-infra"],
            related_paper_ids=["2106.09685", "2305.18290", "2501.12948"],
            related_practice_ids=[],
        ),
        "sft-data-rft": dict(
            title="SFT 数据工程、Loss Masking 与拒绝采样微调（RFT）",
            summary="逐词核对角色、目标和文档边界，用有效 token 归约与逐题覆盖审计拒绝采样。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-sft-peft", order=2, diagram_id="sft-data-rft",
            related_entry_ids=["agentic-rl-infra"],
            related_paper_ids=["2501.12948"],
            related_practice_ids=[],
        ),
        "peft-lora-qlora": dict(
            title="参数高效微调（PEFT）：LoRA、QLoRA、DoRA 与秩/模块工程选型",
            summary="从低秩因子的首步梯度到推理权重合并，核算可训练参数与量化误差。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-sft-peft", order=3, diagram_id="peft-lora-qlora",
            related_entry_ids=["zero-fsdp-sharding", "post-training-sft-rl"],
            related_paper_ids=["2106.09685"],
            related_practice_ids=[],
        ),
        "rlhf-ppo-gae": dict(
            title="经典 RLHF、奖励模型与 PPO / GAE 原理解析",
            summary="追踪奖励、价值、行为概率与参考策略，手算 GAE 并检查 PPO 裁剪梯度。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-preference", order=4, diagram_id="rlhf-ppo-gae",
            related_entry_ids=["grpo-dapo-rlvr"],
            related_paper_ids=["2305.18290"],
            related_practice_ids=[],
        ),
        "dpo-preference-opt": dict(
            title="DPO 与离线偏好优化：隐式奖励、概率双降与长度偏差治理",
            summary="推导偏好间距与梯度权重，用三候选反例诊断双降和长度偏差。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-preference", order=5, diagram_id="dpo-preference-opt",
            related_entry_ids=["rlhf-ppo-gae"],
            related_paper_ids=["2305.18290"],
            related_practice_ids=[],
        ),
        "grpo-dapo-rlvr": dict(
            title="GRPO、DAPO 与可验证奖励强化学习（RLVR）",
            summary="手算同题优势与长短轨迹权重，区分有效问题、采样预算及判题器误差。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-rlvr-distill", order=6, diagram_id="grpo-dapo-rlvr",
            related_entry_ids=["rlhf-ppo-gae"],
            related_paper_ids=["2501.12948"],
            related_practice_ids=[],
        ),
        "on-policy-distillation": dict(
            title="在线策略蒸馏（On-Policy Distillation, OPD）：正向/反向 KL 与 RL 框架复用",
            summary="在学生真实访问的状态上比较正反向 KL，检查教师词表、Top-K 尾部与成本。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-rlvr-distill", order=7, diagram_id="on-policy-distillation",
            related_entry_ids=["grpo-dapo-rlvr"],
            related_paper_ids=["2501.12948"],
            related_practice_ids=[],
        ),
        "agentic-rl-infra": dict(
            title="Agentic RL、多轮工具调用训练与训推不一致（Train-Inference Mismatch）",
            summary="从带版本的工具轨迹重建行为概率，区分策略更新、引擎偏移和路由回放。",
            tags=["后训练", "对齐"],
            subtopic_id="pt-agentic", order=8, diagram_id="agentic-rl-infra",
            related_entry_ids=["inference-engines", "distributed-parallelism"],
            related_paper_ids=["2501.12948"],
            related_practice_ids=[],
        ),
    },
}


PAPERS = {
    "2205.14135": dict(
        coverage_scope="full_paper",
        title="FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        summary="把注意力拆成算术和访存两本账，判断什么中间张量值得重算。",
        tags=["经典论文", "推理基础设施", "每周精选"],
        url="https://arxiv.org/pdf/2205.14135#page=30",
        authors="Tri Dao 等",
        venue_or_date="NeurIPS 2022",
        why_worth_reading="把注意力拆成算术和访存两本账，判断什么中间张量值得重算。",
        what_verified="对照标准注意力，在指定硬件与形状上测量分块融合实现的前向及训练算子表现。",
        where_to_start="先看附录 E.5 图 8 下半图",
        hardware="NVIDIA T4",
        baseline="标准 PyTorch attention",
        metric_scope="注意力算子前向；整模型前向与端到端延迟未报告",
        applicable_conditions="图 8 下半图限定 T4、论文所测头宽与序列长度；上半图另含反向。",
        related_entry_ids=["softmax-concept", "kv-cache", "inference-engines"],
        related_practice_ids=["softmax", "attention"],
    ),
    "2406.09246": dict(
        coverage_scope="abstract_only",
        title="OpenVLA",
        summary="融合视觉特征与语言模型，在机器人示范上训练动作策略。",
        tags=["每周精选"],
        url="https://arxiv.org/abs/2406.09246",
        authors="Moo Jin Kim 等",
        venue_or_date="2024-06",
        why_worth_reading="观察语言监督如何迁移到操控。",
        what_verified="融合视觉特征与语言模型，在机器人示范上训练动作策略。",
        where_to_start="从摘要的视觉编码器描述开始",
        hardware="未报告",
        baseline="RT-2-X",
        metric_scope="真机操作成功率",
        applicable_conditions="真机操作成功率",
        related_entry_ids=["thor"],
        method_md="融合视觉特征与语言模型，在机器人示范上训练动作策略。",
        ablations_md="未报告",
        open_checks=["核对任务与当前项目的差异"],
    ),
    "2304.13705": dict(
        coverage_scope="abstract_only",
        title="Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware",
        summary="ACT 预测一段动作序列，作者展示了低成本双臂平台上的精细操作。",
        tags=["每周精选"],
        url="https://arxiv.org/abs/2304.13705",
        authors="Tony Z. Zhao 等",
        venue_or_date="2023-04",
        why_worth_reading="对照逐步控制与分块动作。",
        what_verified="ACT 预测一段动作序列，作者展示了低成本双臂平台上的精细操作。",
        where_to_start="从摘要的双臂操作任务开始",
        hardware="未报告",
        baseline="未报告",
        metric_scope="真机操作成功率",
        applicable_conditions="真机操作成功率",
        related_entry_ids=["thor"],
        method_md="ACT 预测一段动作序列，作者展示了低成本双臂平台上的精细操作。",
        ablations_md="未报告",
        open_checks=["核对任务与当前项目的差异"],
    ),
    "2309.06180": dict(
        coverage_scope="full_paper",
        title="Efficient Memory Management for Large Language Model Serving with PagedAttention (vLLM)",
        summary="当服务装不下更多请求时，可沿块表区分有效 KV、未来预留和尾块浪费。",
        tags=["经典论文", "推理基础设施"],
        url="https://arxiv.org/pdf/2309.06180",
        authors="Woosuk Kwon 等",
        venue_or_date="SOSP 2023",
        why_worth_reading="当服务装不下更多请求时，可沿块表区分有效 KV、未来预留和尾块浪费。",
        what_verified="分页与共享改变可容纳的并发量；作者分别对照服务曲线、内核延迟与块大小。",
        where_to_start="先看第 4 节图 7 的两张块表，再对照图 18(a,b)。",
        hardware="NVIDIA A100（配置见表 1）",
        baseline="FasterTransformer 与不同内存策略的 Orca",
        metric_scope="服务吞吐与归一化请求延迟；图 18(a) 单列算子延迟",
        applicable_conditions="在给定硬件、输入输出长度分布、请求到达率和采样策略下比较。",
        related_entry_ids=["kv-cache", "inference-engines", "distributed-parallelism"],
        related_practice_ids=["attention"],
    ),
    "2312.07104": dict(
        coverage_scope="full_paper",
        title="SGLang: Efficient Execution of Structured Language Model Programs",
        summary="多次模型调用组成同一程序时，调用之间的共享前缀成为可管理的计算资源。",
        tags=["经典论文", "推理基础设施"],
        url="https://arxiv.org/pdf/2312.07104",
        authors="Lianmin Zheng 等",
        venue_or_date="NeurIPS 2024",
        why_worth_reading="多次模型调用组成同一程序时，调用之间的共享前缀成为可管理的计算资源。",
        what_verified="作者在结构化生成负载上比较程序吞吐，并消融树缓存、调度顺序及前端提示。",
        where_to_start="先看第 3 节的前缀树与图 8，再沿图 4 跟踪一个确定字符串。",
        hardware="NVIDIA A10G，部分实验使用 A100",
        baseline="vLLM、Guidance、LMQL 等（依任务而定）",
        metric_scope="生成程序吞吐、首 token 延迟与缓存命中",
        applicable_conditions="需保留任务结构、前缀重复程度与模型；确定状态链的长度影响约束解码收益。",
        related_entry_ids=["inference-engines", "kv-cache"],
        related_practice_ids=["attention"],
    ),
    "1909.08053": dict(
        coverage_scope="full_paper",
        title="Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism",
        summary="从两层 MLP 的切分次序推导通信位置，比记住并行策略缩写更容易复现。",
        tags=["经典论文", "分布式计算"],
        url="https://arxiv.org/pdf/1909.08053",
        authors="Mohammad Shoeybi 等",
        venue_or_date="arXiv 2019",
        why_worth_reading="从两层 MLP 的切分次序推导通信位置，比记住并行策略缩写更容易复现。",
        what_verified="通过 Transformer 层内并行训练更大模型，再比较不同规模的弱扩展效率。",
        where_to_start="先看第 3 节图 3(a,b)，再将表 1 的配置与图 5 对齐。",
        hardware="NVIDIA V100（DGX-2H）",
        baseline="表 1 单卡基准模型",
        metric_scope="训练弱扩展效率；推理首 token 延迟未报告",
        applicable_conditions="图 5 随卡数改变模型规模；关注混合精度训练和论文的节点互联。",
        related_entry_ids=["distributed-parallelism", "kv-cache"],
        related_practice_ids=["gemm"],
    ),
    "2306.00978": dict(
        coverage_scope="full_paper",
        title="AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration",
        summary="从激活统计解释哪些权重通道需要保护。",
        tags=["经典论文", "推理基础设施"],
        url="https://arxiv.org/pdf/2306.00978",
        authors="Ji Lin 等",
        venue_or_date="MLSys 2024",
        why_worth_reading="从激活统计解释哪些权重通道需要保护。",
        what_verified="比较低比特权重质量，并评估 TinyChat 部署表现。",
        where_to_start="先读激活感知缩放方法，再区分系统与精度实验。",
        hardware="桌面与移动 GPU；依具体实验而定",
        baseline="同位宽权重量化；系统实验另对照 FP16",
        metric_scope="模型质量与系统推理效率分别报告",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["llm-quantization", "gpu-memory-roofline", "kv-cache"],
        related_practice_ids=["gemm"],
    ),
    "2211.17192": dict(
        coverage_scope="full_paper",
        title="Fast Inference from Transformers via Speculative Decoding",
        summary="从概率质量守恒推导多 token 验证。",
        tags=["经典论文", "推理基础设施"],
        url="https://arxiv.org/pdf/2211.17192",
        authors="Yaniv Leviathan 等",
        venue_or_date="ICML 2023",
        why_worth_reading="从概率质量守恒推导多 token 验证。",
        what_verified="表 2 对照不同草稿模型的生成壁钟表现。",
        where_to_start="先读算法 1 的拒绝分支，再看表 2。",
        hardware="单 TPU-v4（表 2）",
        baseline="同一目标模型逐步解码",
        metric_scope="批量 1 生成壁钟时间",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["speculative-decoding", "kv-cache", "inference-engines"],
        related_practice_ids=["attention"],
    ),
    "2401.09670": dict(
        coverage_scope="full_paper",
        title="DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving",
        summary="用首 token 与逐 token 双目标评估集群。",
        tags=["经典论文", "推理基础设施"],
        url="https://arxiv.org/pdf/2401.09670",
        authors="Yinmin Zhong 等",
        venue_or_date="OSDI 2024",
        why_worth_reading="用首 token 与逐 token 双目标评估集群。",
        what_verified="作者分别考察阶段干扰、资源放置与可持续服务率。",
        where_to_start="先看图 1 的上下两幅，再核对第 6 节集群配置。",
        hardware="NVIDIA A100 80GB",
        baseline="同置服务配置",
        metric_scope="延迟约束下的 goodput",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["pd-disaggregation", "kv-cache", "inference-engines", "distributed-parallelism"],
        related_practice_ids=["attention"],
    ),
    "1706.03762": dict(
        coverage_scope="full_paper",
        title="Attention Is All You Need",
        summary="沿图 1 追踪残差、掩码与交叉注意力。",
        tags=["经典论文", "模型架构"],
        url="https://arxiv.org/pdf/1706.03762",
        authors="Ashish Vaswani 等",
        venue_or_date="NeurIPS 2017",
        why_worth_reading="沿图 1 追踪残差、掩码与交叉注意力。",
        what_verified="作者对比翻译质量与训练成本，并改变头数和维度。",
        where_to_start="图 1、第 3.2 节与表 2–3。",
        hardware="8 张 NVIDIA P100（训练）",
        baseline="机器翻译模型与 Transformer 变体",
        metric_scope="翻译 BLEU、训练计算与验证损失",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["transformer-norm-ffn", "attention-evolution", "positional-encoding-rope"],
        related_practice_ids=["attention"],
    ),
    "2104.09864": dict(
        coverage_scope="full_paper",
        title="RoFormer: Enhanced Transformer with Rotary Position Embedding",
        summary="从二维旋转重建相对位置点积。",
        tags=["经典论文", "模型架构"],
        url="https://arxiv.org/pdf/2104.09864",
        authors="Jianlin Su 等",
        venue_or_date="2021 · arXiv",
        why_worth_reading="从二维旋转重建相对位置点积。",
        what_verified="作者在语言建模与下游任务中比较位置编码。",
        where_to_start="第 3 节旋转推导及第 4 节实验。",
        hardware="本笔记未核对",
        baseline="其他位置编码方案",
        metric_scope="任务质量与训练曲线",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["positional-encoding-rope", "attention-evolution", "vlm-vision-bridge"],
        related_practice_ids=["attention"],
    ),
    "2405.04434": dict(
        coverage_scope="full_paper",
        title="DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model",
        summary="分别追踪 KV 潜变量与专家激活路径。",
        tags=["经典论文", "模型架构"],
        url="https://arxiv.org/pdf/2405.04434",
        authors="DeepSeek-AI",
        venue_or_date="2024 · 技术报告",
        why_worth_reading="分别追踪 KV 潜变量与专家激活路径。",
        what_verified="报告区分训练成本与推理效率，并列出路由配置。",
        where_to_start="第 2.1、2.2、3.1.2 及 3.2.3 节。",
        hardware="按报告各实验配置核对",
        baseline="报告中的稠密与稀疏模型对照",
        metric_scope="缓存、训练成本与服务效率分别报告",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["attention-evolution", "moe-architecture", "kv-cache", "frontier-llm-architectures"],
        related_practice_ids=["attention", "gemm"],
    ),
    "2010.11929": dict(
        coverage_scope="full_paper",
        title="An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        summary="沿图 1 追踪 patch 投影与位置嵌入。",
        tags=["经典论文", "多模态与 VLA"],
        url="https://arxiv.org/pdf/2010.11929",
        authors="Alexey Dosovitskiy 等",
        venue_or_date="ICLR 2021",
        why_worth_reading="沿图 1 追踪 patch 投影与位置嵌入。",
        what_verified="图 3 比较不同规模预训练数据上的迁移。",
        where_to_start="第 3.1 节、图 1 与图 3。",
        hardware="TPUv3（训练）",
        baseline="BiT 与不同 ViT 变体",
        metric_scope="ImageNet 分类迁移",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["vit-siglip-encoders"],
        related_practice_ids=["attention"],
    ),
    "2409.12191": dict(
        coverage_scope="full_paper",
        title="Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution",
        summary="从变长网格追踪语言前缀与三轴坐标。",
        tags=["经典论文", "多模态与 VLA"],
        url="https://arxiv.org/pdf/2409.12191",
        authors="Peng Wang 等",
        venue_or_date="2024 · 技术报告",
        why_worth_reading="从变长网格追踪语言前缀与三轴坐标。",
        what_verified="表 7、8 分别对照图像预算和位置编码。",
        where_to_start="第 2.1 与 3.3 节。",
        hardware="本笔记未核对",
        baseline="固定图像 token 与一维 RoPE",
        metric_scope="图像、文档及视频理解任务",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["vit-siglip-encoders", "vlm-vision-bridge", "multimodal-mrope", "visual-token-compression", "vlm-hallucination-grounding"],
        related_practice_ids=["attention"],
    ),
    "2410.24164": dict(
        coverage_scope="full_paper",
        title="π0: A Vision-Language-Action Flow Model for General Robot Control",
        summary="从观测缓存追踪动作流积分。",
        tags=["经典论文", "多模态与 VLA"],
        url="https://arxiv.org/pdf/2410.24164",
        authors="Kevin Black 等（Physical Intelligence）",
        venue_or_date="2024 · arXiv",
        why_worth_reading="从观测缓存追踪动作流积分。",
        what_verified="附录 D 表 I 分列观测与动作前向及通信。",
        where_to_start="图 1、附录 D 表 I 与附录 E。",
        hardware="NVIDIA RTX 4090（表 I）",
        baseline="表 I 的板载与离板链路",
        metric_scope="动作块推理耗时与任务完成度分开评价",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["vla-action-heads", "vla-edge-deployment"],
        related_practice_ids=[],
    ),
    "1910.02054": dict(
        coverage_scope="full_paper",
        title="ZeRO: Memory Optimizations Toward Training Trillion Parameter Models",
        summary="由图 1 推导逐阶段所有权。",
        tags=["经典论文", "分布式计算"],
        url="https://arxiv.org/pdf/1910.02054",
        authors="Samyam Rajbhandari 等",
        venue_or_date="SC 2020",
        why_worth_reading="由图 1 推导逐阶段所有权。",
        what_verified="表 1 比较各并行度下的模型状态账本。",
        where_to_start="图 1、第 5 节、表 1。",
        hardware="NVIDIA V100（训练实验）",
        baseline="复制状态的 DP 与逐阶段分片",
        metric_scope="每卡状态字节数与训练吞吐分别核对",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["zero-fsdp-sharding", "distributed-parallelism"],
        related_practice_ids=["gemm"],
    ),
    "2310.01889": dict(
        coverage_scope="full_paper",
        title="Ring Attention with Blockwise Transformers for Near-Infinite Context",
        summary="沿算法 1 追踪环上的键值块。",
        tags=["经典论文", "分布式计算"],
        url="https://arxiv.org/pdf/2310.01889",
        authors="Hao Liu、Matei Zaharia、Pieter Abbeel",
        venue_or_date="ICLR 2024",
        why_worth_reading="沿算法 1 追踪环上的键值块。",
        what_verified="表 1–2 将本地内存与隐藏传输所需的块大小联系起来。",
        where_to_start="算法 1、表 1–2 及第 4–5 节。",
        hardware="A100 与 TPU（依实验配置）",
        baseline="标准注意力与分块的注意力、前馈网络",
        metric_scope="可训练长度、显存与模型 FLOPs 利用率",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["context-parallelism-ring", "flash-attention-kernels", "distributed-parallelism"],
        related_practice_ids=["attention"],
    ),
    "2412.19437": dict(
        coverage_scope="full_paper",
        title="DeepSeek-V3 Technical Report",
        summary="按图 4–5 与图 7 串联跨机流水、专家通信与高精度累加。",
        tags=["经典论文", "分布式计算"],
        url="https://arxiv.org/pdf/2412.19437",
        authors="DeepSeek-AI",
        venue_or_date="2024 · 技术报告",
        why_worth_reading="按图 4–5 与图 7 串联跨机流水、专家通信与高精度累加。",
        what_verified="表 2 比较流水气泡和内存需求，另单列 FP8 累加路径。",
        where_to_start="§3.2–3.3、表 2、图 7。",
        hardware="NVIDIA H800",
        baseline="表 2 的 1F1B、ZB1P 与 DualPipe",
        metric_scope="流水调度模型与精度设计分别核对",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["pipeline-1f1b-dualpipe", "moe-ep-deepep", "mixed-precision-fp8-training", "moe-architecture", "mtp-and-objectives", "frontier-llm-architectures"],
        related_practice_ids=["gemm"],
    ),
    "2106.09685": dict(
        coverage_scope="full_paper",
        title="LoRA: Low-Rank Adaptation of Large Language Models",
        summary="沿图 1 验证低秩增量的形状与初始化。",
        tags=["经典论文", "后训练与对齐"],
        url="https://arxiv.org/pdf/2106.09685",
        authors="Edward J. Hu 等",
        venue_or_date="ICLR 2022",
        why_worth_reading="沿图 1 验证低秩增量的形状与初始化。",
        what_verified="第 7 节比较注入位置与秩的选择。",
        where_to_start="图 1、第 4.1 节与第 7 节。",
        hardware="依模型与实验配置",
        baseline="全参数微调与不同适配方式",
        metric_scope="下游任务质量与可训练参数数目",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["peft-lora-qlora", "post-training-sft-rl"],
        related_practice_ids=["gemm"],
    ),
    "2305.18290": dict(
        coverage_scope="full_paper",
        title="Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
        summary="沿式 7 重建成对响应的隐式奖励差。",
        tags=["经典论文", "后训练与对齐"],
        url="https://arxiv.org/pdf/2305.18290",
        authors="Rafael Rafailov 等",
        venue_or_date="NeurIPS 2023",
        why_worth_reading="沿式 7 重建成对响应的隐式奖励差。",
        what_verified="第 5 节区分情感控制、摘要和对话的偏好评价。",
        where_to_start="第 4 节、式 7 与附录 A。",
        hardware="本笔记未核对",
        baseline="按任务比较 PPO 等偏好优化方法",
        metric_scope="偏好质量与参考策略偏移",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["dpo-preference-opt", "rlhf-ppo-gae", "post-training-sft-rl"],
        related_practice_ids=[],
    ),
    "2501.12948": dict(
        coverage_scope="full_paper",
        title="DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
        summary="按初版第 2 节追踪冷启动、RL 和蒸馏的数据来源。",
        tags=["经典论文", "后训练与对齐"],
        url="https://arxiv.org/pdf/2501.12948",
        authors="DeepSeek-AI",
        venue_or_date="2025 · 技术报告",
        why_worth_reading="按初版第 2 节追踪冷启动、RL 和蒸馏的数据来源。",
        what_verified="初版第 3 节与第 4.1 节分别评价模型与小模型训练路线。",
        where_to_start="初版第 2.2–2.4 节、3 节和 4.1 节。",
        hardware="本笔记未核对",
        baseline="R1-Zero、R1 与按任务给出的蒸馏模型及其他参照",
        metric_scope="在具体任务采样协议下的推理质量",
        applicable_conditions="限定于笔记所引原论文配置与工作负载。",
        related_entry_ids=["grpo-dapo-rlvr", "sft-data-rft", "on-policy-distillation", "scaling-laws", "post-training-sft-rl"],
        related_practice_ids=[],
    ),
}


# The original short notes remain separately searchable alongside the full guides.
READING_BRIEFS = {
    "1706.03762": r"""[论文全文](https://arxiv.org/pdf/1706.03762)

## 方法与实现
第 3 节图 1 画出编码器、掩码解码器及交叉注意力。第 3.2 节先用缩放点积得到行概率，再对值向量加权；位置 FFN 则对各位置独立使用同一组权重。

参照 [[transformer-norm-ffn|残差骨架]] 追踪图中的 Add & Norm。原作使用 Post-Norm 和两层 ReLU FFN，位置输入采用正弦编码。

## 实验与消融
表 2 对照机器翻译 BLEU 与训练成本；表 3 改变头数、键值维度等配置，使用验证集评估架构变体。

翻译质量与训练成本不能直接代换成现代解码服务的时延。复核头数时应固定模型宽度，并检查单头维度是否同时变化。
""",
    "2104.09864": r"""[论文全文](https://arxiv.org/pdf/2104.09864)

## 方法与实现
第 3 节从希望点积只依赖相对位置出发，在二维子空间中构造复数旋转，并推广至块对角矩阵。

沿 [[positional-encoding-rope|位置旋转推导]] 逐项展开二维乘积。绝对旋转角进入 Q/K，两者内积只留下差角。

## 实验与消融
第 4 节在语言建模与下游任务中比较位置编码，关注训练过程以及序列长度设置。

理论推导约束了分数的形式；训练范围之外的准确率仍是实验问题。本笔记没有复现长文本任务。
""",
    "2405.04434": r"""[论文全文](https://arxiv.org/pdf/2405.04434)

## 方法与实现
第 2.1.2 至 2.1.4 节给出联合低秩 KV 压缩和解耦旋转位置分量；第 2.2 节描述共享专家、路由专家与设备受限路由。

先用 [[attention-evolution|矩阵吸收]] 检查保存潜变量的条件，再沿 [[moe-architecture|专家分派]] 区分每 token 激活量与设备间流量。

## 实验与消融
第 3.1.2 节列出模型超参数，第 3.2.3 节区分训练成本与推理效率；报告的配置和对照随实验而变。

分开记账缓存元素、精度、并发与并行布局。本笔记没有把论文服务结果外推到本地设备，也没有把 V3 的无辅助损失路由追溯给 V2。
""",
    "2412.19437": r"""[技术报告全文，DeepSeek-AI](https://arxiv.org/pdf/2412.19437)

## 方法与实现
第 3.2 节图 4–5 给出 DualPipe 的双向进批和分块重叠；第 3.3 节图 7 描述块尺度与定期提升至 FP32 累加的路径。

将 [[moe-ep-deepep|专家派发]] 放回 [[pipeline-1f1b-dualpipe|流水时序]]，再用 [[mixed-precision-fp8-training|精度路径]] 区分乘数和累加器。结合 [[moe-architecture|专家结构]]、[[mtp-and-objectives|多步训练目标]] 与 [[frontier-llm-architectures|旗舰架构对照]] 核对具体检查点。

## 实验与消融
表 2 比较多种流水调度的气泡与内存要求，其中前反向重叠块的用时是独立变量。第 3.3 节讨论 H800 上的有限精度中间累加。

表 2 的相对参数与激活驻留开销须按该表的并行分段假设解释。端到端训练成本还包含其他模型和系统设计，单项措施的收益需独立对照。
""",
    "2205.14135": r"""# FlashAttention · 算子阅读笔记
[论文全文，附录 E.5 图 8](https://arxiv.org/pdf/2205.14135#page=30)

## 方法与实现
标准分步实现先生成 $S=QK^\top/\sqrt d$，再生成概率 $P$，随后计算 $PV$。序列变长时，HBM 中的两张中间矩阵按长度平方增长。阅读第 3 节算法 1 时，给每个张量标出驻留层级：Q/K/V 的小块进入片上 SRAM，分数块在片上消费，行状态随块更新。

在线 Softmax 为每行保存最大值、指数和及加权输出。遇到更大的分数时，把已有指数和与输出分子一同重标定，再加入当前块。遍历所有有效键后归一化，仍覆盖精确注意力的全部项。反向根据保存的行统计量和 Q/K/V 重算局部分数与概率，用额外乘加换取更少的 HBM 读写；三角掩码和 dropout 需要在前后向一致。

| 核对对象 | 分步实现 | 分块融合 |
|---|---|---|
| 中间概率 | 写入 HBM 后再读回 | 在片上消费当前块 |
| 反向所需状态 | 可保留整张概率矩阵 | 读取行统计量并重算局部概率 |

## 实验与消融
先看附录 E.5 图 8 下半图。硬件是 NVIDIA T4，对照是标准 PyTorch attention；注意力算子前向；整模型前向与端到端延迟未报告（此处限定于这张子图）。上半图把前向与反向合计。切换子图会改变分子、分母所计的工作，不能把曲线直接移作应用延迟。

E.5 对不同 GPU 的讨论给出了另一条线索：可用片上空间改变可用块大小，块大小又改变重读次数。跨卡曲线同时受到带宽和算力等差异影响；该图未独立拆出在线归一化、平铺和反向重算各自贡献的毫秒数。

## 待核对
- 固定头宽、精度、序列长度与因果掩码后，分别测量前向算子、模型前向与完整请求。
- 检查现代 PyTorch 对照实际选择的后端；若已经分派到融合实现，应记录内核名。
""",
    "2309.06180": r"""# PagedAttention · 从块表到服务吞吐
[论文全文，第 4 节图 7、表 1 与图 18](https://arxiv.org/pdf/2309.06180)

## 方法与实现
请求开始时，输出长度未知。按上限预占连续 KV 会占住未来可能用不到的空间；要求物理连续还会让零散空闲区难以利用。第 4 节图 7 把两条序列并排画出：逻辑块编号各自连续，物理块可以交错。解码内核查块表，把逻辑位置翻译成物理块和块内偏移，然后在正确的序列顺序上做注意力。

分支请求可以共享已经写好的块，引用计数决定何时归还。若两个分支继续写同一未满尾块，先复制再分叉；只读整块则能继续共享。释放请求时逐块减引用。检验实现可构造两个相同前缀、不同首个生成 token 的请求，验证两条输出互不污染。

| 层次 | 要观察的量 | 解读 |
|---|---|---|
| 分配器 | 有效 KV 占用、尾块空槽 | 解释还能接纳多少请求 |
| 内核 | 固定批量和上下文长度下的延迟 | 量出间接寻址代价 |
| 服务 | 到达率与归一化请求延迟 | 比较相同延迟约束下的吞吐 |

## 实验与消融
表 1 把模型规模与 NVIDIA A100 配置对应起来；第 6 节使用 FasterTransformer 和不同内存策略的 Orca 对照。测量对象是服务工作负载，包含调度与批量变化。论文通过可容纳的批量解释吞吐变化。

图 18(a) 固定批量考察 attention kernel，分页实现有块表开销；图 18(b) 改变块大小，观察 ShareGPT 和 Alpaca 负载上的归一化延迟。小块减轻尾部浪费，大块更易形成规整访问；最合适的块大小依长度分布而变。

## 待核对
- 对齐输入、输出长度分布、采样分支数与到达过程，再比较服务曲线。
- 用同一批量复测内核，用同一延迟预算复测吞吐，并单列页表与尾块开销。
""",
    "2312.07104": r"""# SGLang · 结构化生成程序阅读笔记
[论文全文，第 3、4 节与图 8](https://arxiv.org/pdf/2312.07104)

## 方法与实现
把一次程序执行展开为多次模型调用：不同分支可能先读相同示例，再提出不同问题。RadixAttention 在基数树中记录 token 序列到 KV 的对应关系。请求沿树匹配最长前缀，复用已有槽；遇到部分匹配的边则拆分，生成的后缀作为新分支插入。活跃路径受保护，空闲叶按访问时间回收。

调度顺序影响能否在前缀被逐出前使用它。优先处理共享较长前缀的请求可改善局部性，但要关注短前缀用户的排队时间。图 4 说明另一类优化：若正则约束的若干连续状态只有唯一合法后继，可一次推进确定的字符串，再回到有分支的采样位置。重分词和 KV 补算是执行的一部分。

| 复用对象 | 适用例子 | 失效条件 |
|---|---|---|
| 已算好的前缀 | few-shot、多轮对话、树搜索 | 早期 token 不同或 KV 已回收 |
| 唯一合法输出段 | JSON 字段名与固定标点 | 状态存在多个合法选择 |

## 实验与消融
实验设置列出 NVIDIA A10G，并在部分实验使用 A100；对照包括 vLLM、Guidance 和 LMQL。吞吐与首 token 延迟描述生成程序的运行表现，解释时需保留任务和模型。图 8(a,b) 比较缓存命中情况，图 8(c) 在不同工作负载上对照无缓存、无树结构及替代调度策略。

去掉缓存会引入重复 prefill；改变排序会改变同一个缓存预算的复用机会。将这两项分别与完整配置对照，才有机会区分“可复用”与“及时复用”。该图并未给出所有部署上通用的尾延迟保证。

## 待核对
- 同时记录按 token 加权的前缀命中率与请求级等待时间，检查热点前缀和饥饿现象。
- 给约束解码构造固定文本多、自由字段多两种 schema，分别检查合法性、吞吐与输出分布。
""",
    "2306.00978": r"""# AWQ · 保护敏感输入通道
[MLSys 2024，作者项目页与论文](https://hanlab.mit.edu/projects/awq)

## 方法与实现
先在校准样本上统计输入激活，寻找误差影响较大的输入通道。沿输入维对权重进行缩放，并对激活施以逆缩放，可保持原浮点乘积，再搜索对低比特量化更有利的尺度。重要通道无需单独走高精度分支，便于使用规则的打包权重与分组内核。

用 [[llm-quantization|量化参考实现]] 比较同一权重、同一组长的 RTN 与激活感知缩放。除权重误差外还应测层输出误差；输入尺度会改变两者的排序。

## 实验与消融
作者将模型精度比较与 TinyChat 系统效率实验分开。前者考察语言或多模态任务质量，后者比较特定实现下的推理效率。系统曲线含权重打包、解量化和内核选择；不能据此给出本机单个 GEMM 的加速倍数。

复核时记录设备、输入长度、并发、位宽和 FP16 对照实现，并用 [[gpu-memory-roofline|带宽模型]] 判断权重读取是否为主导。此笔记未复现设备端性能；KV 是否量化须另外说明。
""",
    "2211.17192": r"""# Speculative Decoding · 验证后的输出分布
[ICML 2023，算法 1 与表 2](https://arxiv.org/pdf/2211.17192)

## 方法与实现
同一前缀上先从小模型采样，再由目标模型并行评估多个前缀。如果提议被拒绝，就从目标超过提议的剩余概率质量采样，再截断其后候选。算法 1 的接受、修正和全部通过时的额外采样共同恢复目标分布。

用 [[speculative-decoding|投机解码推导]] 核对两个离散分布的质量守恒，再把条件前缀换成真实 token 序列。需要保存或重算提议概率，并回滚无效候选的 [[kv-cache|KV]]。

## 实验与消融
论文表 2 在单 TPU-v4、批量 1 的设定中比较不同近似模型，报告相对逐步目标解码的壁钟时间收益。更强的草稿通常更昂贵，接受率和草稿步耗时必须一起读。

这些条件没有覆盖持续批处理服务的排队与高负载验证成本。迁移到 GPU 时，应分别测候选生成时间、目标验证时间与每轮实际输出数。
""",
    "2401.09670": r"""# DistServe · 给两个阶段分别定容量
[OSDI 2024，图 1 与第 6 节](https://arxiv.org/pdf/2401.09670)

## 方法与实现
图 1 的上下两幅分别观察首 token 与逐 token 延迟。长提示的矩阵计算与正在生成的短步竞争同一执行轮次，造成两类 SLO 的配置冲突。作者分开部署预填充与解码，在放置决策中考虑各阶段资源、链路以及 KV 交接。

先读 [[pd-disaggregation|传输字节算例]]，再检查图中模型形状与负载是否相同。即使总卡数一致，TP 布局与节点间带宽也会改变最合适的拆分。

## 实验与消融
图 1 使用单张 80GB A100 的合成负载说明干扰。第 6 节系统评估采用多节点 A100 集群，并与同置服务配置对照；这里的容量指标是满足延迟目标的服务请求率。单卡干扰图与集群 goodput 不可当作同一量纲的加速比。

迁移到个人集群前，应记录 TTFT/TPOT 阈值、到达过程、资源总数、有效单向带宽，并单列传输与排队。本文笔记没有本地服务压测数据。
""",
    "2010.11929": r"""[论文全文，ICLR 2021](https://arxiv.org/pdf/2010.11929)

## 方法与实现
图 1 与第 3.1 节将不重叠 patch 展平并共享一次线性投影，加入类别标记和可学习的位置嵌入，再进入标准 Transformer 编码器。

复核 [[vit-siglip-encoders|视觉编码器]] 时，从一个输入像素跟到一个 patch，再跟到类别标记。分类微调可以改变输入网格，原文对预训练位置嵌入做二维插值；插值不能恢复下采样丢失的细节。

## 实验与消融
第 4.3 节图 3 对照不同预训练数据规模下的 ImageNet 迁移，分别列出 ViT 变体与 BiT，曲线需要结合预训练集解读。

横轴改变了预训练数据。阅读时固定模型变体再比较数据规模；换 patch 大小也会改变序列长度。分类迁移表现无法直接推出文档识字能力。
""",
    "2409.12191": r"""[论文全文](https://arxiv.org/html/2409.12191v1)

## 方法与实现
第 2.1 节将不同形状图像编码为可变长度网格，合并相邻空间特征，并给文本、图像与视频分配多模态旋转坐标。

沿 [[vlm-vision-bridge|视觉连接器]] 核对投影前后的网格，再用 [[multimodal-mrope|三轴坐标]] 跟踪同一帧中相邻两列。位置设计、视觉塔和语言模型的职责可以分别验证。

## 实验与消融
第 3.3 节表 7 比较固定与动态图像 token 预算，表 8 比较 1D-RoPE 与 M-RoPE，后者按图像和视频任务分别列出结果。

表 7 的平均图像长度依赖数据集，不能视为每张图的固定开销。读 [[visual-token-compression|视觉预算]] 时先记录任务需要的细节，再区分输入分辨率与语言前缀长度。
""",
    "2410.24164": r"""[论文全文，Physical Intelligence](https://arxiv.org/pdf/2410.24164)

## 方法与实现
图 1 与附录 D 给出视觉语言主干和独立动作专家的分工，观测前缀可缓存，动作块通过十步流匹配积分生成。

对照 [[vla-action-heads|连续动作头]]，记录噪声时刻、物理控制时刻与块内序号。视图和指令进入观测编码；更新噪声动作时复用同一观测条件。

## 实验与消融
附录 D 表 I 在 RTX 4090、三路图像下区分视觉编码、观测前向、动作专家迭代与离板通信；附录 E 另述任务评估口径。

阅读 [[vla-edge-deployment|控制周期预算]] 时分开单次出块延迟、块内动作频率与按任务定义的执行评分。原实验使用特定平台，不能由此得到 Jetson 上的真机控制尾延迟。
""",
    "1909.08053": r"""# Megatron-LM · 层内并行阅读笔记
[论文全文，第 3 节图 3、表 1 与图 5](https://arxiv.org/pdf/1909.08053)

## 方法与实现
从图 3(a) 的两个矩阵乘法入手。第一层按输出特征切开，每张卡独立得到一片中间激活，可以直接在本地做 GeLU。第二层按输入特征切开，每张卡产出完整输出形状的部分和；在残差相加前归约一次。若反过来切第一层，非线性激活前就得先凑齐部分和。

图 3(b) 把同样的配对用于注意力头和输出投影。论文的 f/g 是一对共轭通信算子：一处前向透传、反向求和，另一处前向求和、反向透传。画出梯度的来源，就能解释为何基本 Transformer 块在前向与反向各需两次归约。

| 边界 | 前向 | 反向 |
|---|---|---|
| 复制输入进入列并行层 | 透传本地副本 | 将各片对输入的贡献相加 |
| 行并行层输出离开 TP 域 | 求和得到完整输出 | 每片接收同一上游梯度 |

## 实验与消融
表 1 列出不同模型宽度、深度与并行卡数。图 5 的参考点是单张 NVIDIA V100 训练基准模型，比较模型并行以及叠加数据并行时的弱扩展效率。随着卡数增加，模型配置也改变；这张图不能用于估算同一固定任务的强扩展加速比。

对照时应同时读表 1 和图 5，特别留意按模型并行扩展与再加数据并行对应的全局批量设置。此处未给出把每项效率损失独立分解为 collective、矩阵尺寸变化和优化器时间的消融值。

## 待核对
- 用单卡全权重结果核对各 TP 分片的前向与输入梯度，归约之后再加一次偏置。
- 在目标拓扑下测量各层消息大小对应的 AllReduce 时间，再判断是否将 TP 延伸到节点间。
""",
    "1910.02054": r"""[论文全文，SC 2020](https://arxiv.org/pdf/1910.02054)

## 方法与实现
图 1 与第 5 节依次按数据并行 rank 划分优化器、梯度与参数，计算某层前动态取得所需权重。

从 [[distributed-parallelism|并行维度]] 确定数据并行组，再用 [[zero-fsdp-sharding|每卡状态账本]] 重算图中的字节数。分片消除了重复状态；执行某一层时所需的完整参数仍有物化窗口。

## 实验与消融
表 1 给出不同并行度下的模型状态容量。该表是解析账本，论文的实际分布式训练吞吐另行评估。

比较时固定参数数目、数据类型及分片度，再单列最大通信桶、激活与碎片。表内常驻字节不能直接作为训练峰值或速度预测。
""",
    "2310.01889": r"""[论文全文，ICLR 2024](https://arxiv.org/pdf/2310.01889)

## 方法与实现
算法 1 保留本地查询块，使相邻主机交换键值块，并把接收过程与当前块计算配对。

用 [[flash-attention-kernels|在线分块归约]] 追踪逐行最大值与分母，再沿 [[context-parallelism-ring|上下文并行]] 判断块能否在下一次计算前到达。与 [[distributed-parallelism|逐位置 SP]] 对比时，先标明注意力看到的序列范围。

## 实验与消融
表 1 比较内存项，表 2 按硬件给出隐藏传输所需的块长条件。第 4–5 节按硬件与模型配置比较可训练长度和利用率。

论文在 A100 与多代 TPU 上评估。换成低带宽链路或较小本地块时，不能沿用论文的重叠条件；反向通信与临时收发缓冲也要单列。
""",
    "2106.09685": r"""[论文全文，ICLR 2022](https://arxiv.org/pdf/2106.09685)

## 方法与实现
第 4.1 节、图 1 将冻结线性权重的增量分解为低秩矩阵乘积；其中一个因子初始为零，保留原有前向函数。

沿 [[peft-lora-qlora|低秩适配]] 核对三个张量的维度，再将增量写回稠密权重，比较合并前后同一输入的输出。[[post-training-sft-rl|后训练全景]] 中的目标函数与可训练参数范围可以独立选择。

## 实验与消融
第 7 节分别分析注入哪些权重及秩的选取，比较时需要记录目标模块和可训练参数预算。

只改 query、value 与同时改多个投影会改变增量的落点；同样的秩也可能对应不同参数总量。原论文的模块选择实验不能直接当作 QLoRA 的低比特部署实验。
""",
    "2305.18290": r"""[论文全文，NeurIPS 2023](https://arxiv.org/pdf/2305.18290)

## 方法与实现
第 4 节与附录 A 由带参考 KL 的最优策略表达奖励，配对相减消去只依赖提示词的配分项，式 7 给出直接偏好损失。

用 [[dpo-preference-opt|隐式奖励推导]] 重算两个响应的校正对数比。再对照 [[rlhf-ppo-gae|显式奖励与 PPO]] 的采样路径：两种做法都利用偏好，但训练时读取的数据和需驻留的模型不同。

## 实验与消融
第 5 节比较情感控制、摘要和对话等任务上的偏好优化，评价时同时关注奖励或胜率以及相对参考策略的偏移。

摘要偏好的评测设置与受控情感任务不同，应在同一任务、提示集合与评判口径内比较。[[post-training-sft-rl|全景章]] 提供训练信号的并列对照。
""",
    "2501.12948": r"""[初版全文，2025 年 1 月](https://arxiv.org/html/2501.12948v1)

## 方法与实现
初版第 2.2–2.4 节区分 R1-Zero 的直接 RL、R1 的冷启动与多阶段训练，以及对较小稠密模型进行的轨迹监督蒸馏。

按 [[sft-data-rft|筛选数据]] 与 [[grpo-dapo-rlvr|组内优势]] 追踪每个阶段的样本来源。小模型蒸馏使用整理后的轨迹，这与 [[on-policy-distillation|学生在线前缀蒸馏]] 的监督位置不同。

## 实验与消融
初版第 3 节列出 R1 与蒸馏模型在推理等任务上的评估，第 4.1 节另行比较小模型上的蒸馏与强化学习。

阅读 [[scaling-laws|推理期计算预算]] 时应核对采样次数、解码设置和聚合方式。第 2.2 节的自我复查样例用于展示行为；估计发生率还需要独立样本和一致的标注规则。参见 [[post-training-sft-rl|后训练全景]]。
""",
}


WEEKLY_NOTES = {
    "2205.14135": ("FlashAttention.md", """FlashAttention
https://arxiv.org/pdf/2205.14135#page=30
先看附录 E.5 图 8 下半图
按块读取 Q/K/V 并在线更新 Softmax。
硬件：NVIDIA T4；对照：标准 PyTorch attention；测量范围：注意力算子前向；整模型前向与端到端延迟未报告。"""),
    "2406.09246": ("OpenVLA.md", """OpenVLA
https://arxiv.org/abs/2406.09246
从摘要的视觉编码器描述开始
融合视觉特征与语言模型，在机器人示范上训练动作策略。
硬件：未报告；对照：RT-2-X；测量范围：真机操作成功率。"""),
    "2304.13705": ("Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware.md", """Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
https://arxiv.org/abs/2304.13705
从摘要的双臂操作任务开始
ACT 预测一段动作序列，作者展示了低成本双臂平台上的精细操作。
硬件：未报告；对照：未报告；测量范围：真机操作成功率。"""),
}


RING = """# Thor 六帧推理示范。父进程创建共享内存，向生产者和消费者传递名字。
from multiprocessing.shared_memory import SharedMemory
from contextlib import contextmanager

def create_ring(slot_bytes, free_slots):
    ring = SharedMemory(create=True, size=6 * slot_bytes)
    for slot in range(6):
        free_slots.put(slot)
    return ring  # 父进程在两个子进程退出后 close 和 unlink

def write_frame_to_shm(ring, frame, slot_bytes, free_slots, ready):
    if len(frame) > slot_bytes:
        raise ValueError("frame too large")
    slot = free_slots.get()
    start = slot * slot_bytes
    ring.buf[start:start + len(frame)] = frame
    ready.put((slot, len(frame)))  # 只发送描述符

@contextmanager
def consumer_read_zero_copy(ring, slot_bytes, free_slots, ready):
    slot, length = ready.get()
    start = slot * slot_bytes
    view = ring.buf[start:start + length]
    try:
        yield view  # 推理预处理直接读取共享内存视图
    finally:
        view.release()
        free_slots.put(slot)
"""
BENCH = """# Thor 六帧推理 · 教学示范实验记录
目标设备：Orin/Thor 级边缘目标；固定六帧输入与同一模型。
整条链路端到端耗时：队列传帧 48.2 ms；共享内存环 39.6 ms。
现有材料缺少单项计时。未单独测量共享内存拷贝，无法把总差值归给它。
"""

THOR = dict(
    id="thor",
    entry_type="project",
    title="Thor 六帧推理共享内存优化",
    summary="数据流示范：生产者写入共享槽，消费者读取同一段内存。",
    tags=["IPC", "推理基础设施"],
    body=dict(
        category_id="projects",
        overview="固定六帧输入的生产者先把像素写入共享槽，再通过就绪队列发布槽号与有效长度。消费者依据描述符创建 memoryview，预处理读完后释放视图、归还槽位。空闲队列同时承担背压：所有槽都在使用时，生产者等待。\n\n| 数据或控制 | 从哪里到哪里 | 谁决定可复用 |\n|---|---|---|\n| 帧字节 | 生产者缓冲 → 共享页 | 消费者完成读取 |\n| 槽号、长度 | 就绪队列 → 消费者 | 发布前先完成写入 |\n| 空闲槽号 | 消费者 → 空闲队列 | 下一次领取获得写权 |",
        personal_contribution="示范贡献：实现槽位交接并对比端到端耗时。",
        contribution_confirmed=True,
        interview_short_pitch="我用空闲队列约束槽的复用，用就绪队列传递帧描述符，随后核对整条链路延迟。",
        experiment_conditions="教学示范采用 Orin/Thor 级边缘目标，固定模型与六帧输入，比较队列传帧和共享内存环两条链路。对照与计时范围见下方实验记录。若要拆分原因，下一轮应分别给写槽、排队等待、读视图和模型计算布点，并记录同步边界及多次运行的分布。",
        limitations=["现有材料缺少单项计时，不能将端到端差值归因于共享内存拷贝。"],
        related_practice_ids=["softmax"],
        related_entry_ids=["ipc", "inference-engines"],
        related_paper_ids=["2406.09246", "2304.13705"],
    ),
)

# Field, source, claim, exact excerpt, evidence status.
THOR_EVIDENCE = (
    ("key_decisions", "thor_frame_ring.py", "队列只交接槽号与长度，消费者直接读取共享内存。", "ready.put((slot, len(frame)))", "verified"),
    ("results", "thor_6frame_bench.md", "六帧端到端耗时从 48.2 ms 降至 39.6 ms。", "整条链路端到端耗时：队列传帧 48.2 ms；共享内存环 39.6 ms。", "verified"),
    (None, "thor_6frame_bench.md", "现有材料缺少单项计时，不能将端到端差值归因于共享内存拷贝。", "现有材料缺少单项计时。未单独测量共享内存拷贝，无法把总差值归给它。", "missing_metric"),
)

THOR_QUESTIONS = (
    ("如何避免生产者覆盖尚未读完的帧？", "thor_frame_ring.py"),
    ("如何设计单步拷贝计时实验？", "thor_6frame_bench.md"),
)


STOCK_IDS = frozenset({"thor", *PAPERS}.union(*CONCEPTS.values()))
