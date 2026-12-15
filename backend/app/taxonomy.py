BRANCHES = {
    "architecture": (
        "一、模型架构与核心机制",
        "Attention 演进、位置编码、Norm/FFN 与 MoE",
    ),
    "multimodal-vla": (
        "二、多模态与 VLA 架构",
        "ViT 动态分辨率、视觉对齐投影与具身动作策略",
    ),
    "inference": (
        "三、推理系统与底层加速",
        "KV Cache、FlashAttention、推理框架与零拷贝 IPC",
    ),
    "distributed": ("四、分布式计算与训练", "DP/ZeRO/FSDP、TP、PP、EP 与 CP/SP"),
    "post-training": ("五、后训练与对齐", "SFT、PEFT (LoRA) 与 RL (PPO/DPO/GRPO/OPD)"),
    "papers-models": (
        "六、经典论文与模型演化线",
        "里程碑论文精读与近期模型家族架构对比",
    ),
    "projects": ("七、个人项目与实战", "个人工程项目卡、证据锚点与面试复盘"),
}


def category(entry):
    chosen = entry["body"].get("category_id")
    if isinstance(chosen, str) and chosen in BRANCHES:
        return chosen
    if entry["entry_type"] == "paper":
        return "papers-models"
    if entry["entry_type"] == "project":
        return "projects"
    tags = " ".join(entry["tags"]).casefold()
    for branch, terms in [
        ("multimodal-vla", ("多模态", "具身", "视觉", "vla")),
        ("post-training", ("后训练", "对齐", "lora", "sft", "rlhf")),
        ("distributed", ("分布式", "并行", "fsdp")),
        ("inference", ("推理", "ipc", "算子", "缓存")),
    ]:
        if any(term in tags for term in terms):
            return branch
    return "architecture"


BRANCH_ROADMAPS = {
    "architecture": "architecture-stack-roadmap",
    "multimodal-vla": "multimodal-vla-roadmap",
    "inference": "inference-stack-roadmap",
    "distributed": "distributed-stack-roadmap",
    "post-training": "post-training-stack-roadmap",
}

BRANCH_SECTIONS = {
    "architecture": (
        ("arch-blocks", "A. 基础骨架与归一化", "先追踪残差流，再给每个位置选择坐标。"),
        ("arch-attention", "B. 注意力与长上下文机制", "比较逐位置检索、低秩压缩与固定状态。"),
        ("arch-moe-scaling", "C. 稀疏专家与扩展定律", "分开计算总容量、激活计算与训练预算。"),
        ("arch-frontier", "D. 生成目标与旗舰架构演化", "从预测目标出发，按具体检查点阅读架构。"),
    ),
    "multimodal-vla": (
        ("vlm-vision", "A. 视觉编码与高分辨率输入", "从图像网格追踪语言模型收到的前缀。"),
        ("vlm-alignment", "B. 多模态位置编码与 Token 压缩", "在空间、时间与缓存预算之间选择表示。"),
        ("vlm-unified", "C. 统一多模态与幻觉治理", "比较生成目标，检验视觉回答的局部证据。"),
        ("embodied-vla", "D. 具身智能与 VLA 动作策略", "从动作分布推导真机的控制周期。"),
    ),
    "inference": (
        ("hardware-memory", "A. 硬件与底层访存", "先算每次访存能换来多少计算，再看逐行归约。"),
        ("attention-kv", "B. 注意力与 KV 显存核心", "跟踪历史状态的字节数与注意力内核的切分方式。"),
        ("compression-decoding", "C. 模型压缩与解码加速", "从减少权重读取，到一次验证多个生成位置。"),
        ("serving-scheduling", "D. 服务引擎与集群调度", "把单步执行放进有队列、缓存和链路的服务系统。"),
        ("compile-edge", "E. 编译优化与边缘具身部署", "沿控制周期核对 CPU 发射、设备执行与帧交接。"),
    ),
    "distributed": (
        ("dist-comms", "A. 互联拓扑与集合通信原语", "先标出每块数据的去向与链路。"),
        ("dist-sharding", "B. 数据并行、ZeRO/FSDP 与张量/序列并行", "核算每卡的状态与局部激活。"),
        ("dist-pipeline-moe", "C. 流水线调度与 MoE 专家并行", "沿微批的依赖追踪等待与热点。"),
        ("dist-longctx-precision", "D. 长上下文并行与混合精度训练", "对照序列布局、通信与数值精度。"),
    ),
    "post-training": (
        ("pt-sft-peft", "A. 后训练全景、SFT 与参数高效微调", "从示范数据追踪监督位置与可训练参数。"),
        ("pt-preference", "B. 奖励建模与偏好优化（RLHF / PPO / DPO）", "比较成对偏好、价值估计与参考策略。"),
        ("pt-rlvr-distill", "C. 可验证强化学习与在线蒸馏（GRPO / OPD）", "区分组内结果奖励和逐步教师分布。"),
        ("pt-agentic", "D. Agentic RL、工具调用与训推一致性", "回放多轮轨迹，核对动作与行为概率。"),
    ),
}


def topic_tree(catalog):
    from .services.vault import attach_relations

    tree = {
        key: dict(
            id=key,
            title=name,
            description=desc,
            entries=[],
            sections=[],
            linked_papers=[],
            roadmap_diagram_id=None,
        )
        for key, (name, desc) in BRANCHES.items()
    }
    sections = {}
    for branch, specs in BRANCH_SECTIONS.items():
        tree[branch]["roadmap_diagram_id"] = BRANCH_ROADMAPS[branch]
        for key, title, subtitle in specs:
            group = dict(id=key, title=title, subtitle=subtitle, entries=[])
            sections[branch, key] = group
            tree[branch]["sections"].append(group)
    branch_for = {entry["id"]: category(entry) for entry in catalog}
    order = {}
    for entry in attach_relations(catalog, catalog):
        branch = branch_for[entry["id"]]
        ref = {k: entry[k] for k in ("id", "entry_type", "title", "summary")}
        tree[branch]["entries"].append(ref)
        sub = entry["body"].get("subtopic_id")
        if isinstance(sub, str) and (branch, sub) in sections:
            sections[branch, sub]["entries"].append(ref)
            rank = entry["body"].get("order")
            order[entry["id"]] = rank if type(rank) is int else float("inf")
        if branch == "papers-models" and entry["entry_type"] == "paper":
            neighbors = entry["related_entries"] + entry["backlinks"]
            for target in {branch_for[n["id"]] for n in neighbors} - {branch}:
                tree[target]["linked_papers"].append(
                    dict(**ref, arxiv_id=entry["body"].get("arxiv_id"))
                )
    for section in sections.values():
        section["entries"].sort(key=lambda e: (order[e["id"]], e["title"], e["id"]))
    return list(tree.values())
