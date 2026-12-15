import { useState } from "react";
import { Maximize2 } from "lucide-react";
import { Modal } from "./ui";

const PLATES: Record<string, { title: string; alt: string }> = {
  "architecture-stack-roadmap": { title: "模型架构的四层研习路径", alt: "基础骨架 · RMSNorm / RoPE。注意力 · KV / 递归状态。专家与规模 · MoE / Scaling。训练目标 · MTP / 架构对照" },
  "transformer-norm-ffn": { title: "残差、归一化与门控前馈层", alt: "Pre-Norm · 保留恒等支路。Post-Norm · 加和后归一。RMSNorm · 均方根缩放。SwiGLU · 门控乘积再投影" },
  "positional-encoding-rope": { title: "旋转位置与分频带外推", alt: "Q / K · 按位置旋转。内积 · 依赖相对位移。高频 · 保持局部分辨率。低频 · 插值延伸范围" },
  "linear-hybrid-attention": { title: "逐位置检索与递归状态", alt: "全注意力 · 逐位置 KV。递归层 · 固定大小状态。滑窗层 · 保留近期 KV。混合层 · 周期性全注意力" },
  "moe-architecture": { title: "共享专家与稀疏分派", alt: "输入 · 计算路由分数。共享专家 · 每次激活。路由专家 · Top-K 选择。输出 · 加权合并" },
  "scaling-laws": { title: "训练预算与测试时计算", alt: "等计算量 · 改变参数规模。谷底 · 比较验证损失。服务成本 · 摊薄训练开销。推理预算 · 测量任务收益" },
  "mtp-and-objectives": { title: "下一词与顺序多步预测", alt: "主干状态 · 预测下一词。深度一 · 接入下一词嵌入。深度二 · 复用前级隐状态。推理 · 并行验证草稿" },
  "frontier-llm-architectures": { title: "公开检查点的架构对照", alt: "Llama 3 8B · GQA / Dense。DeepSeek-V3 · MLA / MoE。Qwen2.5 7B · GQA / Dense。Qwen3-Next · DeltaNet / MoE" },
  "multimodal-vla-roadmap": { title: "视觉输入到具身动作的四段路径", alt: "视觉编码与接入。位置与压缩。理解与视觉锚定。动作与控制周期" },
  "vit-siglip-encoders": { title: "从图像分块到图文对齐", alt: "ViT · 局部投影。CLIP · 批内分类。SigLIP · 成对判别。NaViT · 隔离图像" },
  "vlm-vision-bridge": { title: "视觉网格到语言前缀", alt: "动态分辨率网格。邻域合并与投影。固定查询读取。语言模型前缀" },
  "multimodal-mrope": { title: "时间与空间的旋转频带", alt: "文本共享序号。图像行列坐标。视频时间坐标。交错分配频带" },
  "visual-token-compression": { title: "视觉长度与细节预算", alt: "时域采样。视觉窗口。空间合并。语言侧 KV" },
  "unified-multimodal-models": { title: "理解与生成的视觉路径", alt: "语义编码。离散码本。连续潜变量。因果与块内双向" },
  "vlm-hallucination-grounding": { title: "从全图定位到局部核验", alt: "全图找字段。原图裁剪。核验笔画与单位。回答或标记不可读" },
  "vla-action-heads": { title: "四种动作序列预测路线", alt: "离散动作码。ACT 条件潜变量。动作扩散。速度场积分" },
  "vla-edge-deployment": { title: "从曝光时刻到关节执行", alt: "慢环子目标。快环本体反馈。动作块有效期。共享帧缓冲" },
  "distributed-stack-roadmap": { title: "分布式训练的四层系统图", alt: "互联与集合通信。状态与矩阵切分。流水与专家路由。上下文与数值精度" },
  "collective-comms-topology": { title: "集合通信与两级互联", alt: "四卡环形归约。按目的地派发。节点内 NVLink。节点间 IB / RoCE" },
  "distributed-parallel": { title: "张量并行与流水时序", alt: "DP · 样本。TP / PP · 宽度与深度。EP · 专家。CP · 序列位置" },
  "zero-fsdp-sharding": { title: "ZeRO 与 FSDP 的每卡显存账本", alt: "优化器分片。梯度分片。参数分片。逐层收集与释放" },
  "megatron-tp-sp": { title: "列切分、行切分与序列并行", alt: "列并行投影。本地非线性。行并行部分和。按位置归约与收集" },
  "pipeline-1f1b-dualpipe": { title: "四段流水的填充与排空", alt: "GPipe 分期前反向。1F1B 交替执行。双向进批。流水与专家通信重叠" },
  "moe-ep-deepep": { title: "专家并行的派发与回收", alt: "按目的地分桶。Dispatch。专家 Grouped GEMM。Combine" },
  "context-parallelism-ring": { title: "长序列注意力的两种数据布局", alt: "本地查询。环传 KV。头与序列转置。因果负载均衡" },
  "mixed-precision-fp8-training": { title: "浮点格式与分块缩放", alt: "符号、指数与尾数。激活与权重尺度。部分和提升。高精度更新" },
  "post-training-stack-roadmap": { title: "后训练的四层学习路径", alt: "示范与低秩适配。偏好比较。验证奖励与蒸馏。多轮工具与训推一致性" },
  "post-training-pipeline": { title: "训练信号与低秩更新", alt: "预训练基座。SFT / RFT 冷启动。偏好或在线监督。评估与部署" },
  "sft-data-rft": { title: "对话标签与拒绝采样回流", alt: "角色掩码。采样候选。验证与去重。监督回流" },
  "peft-lora-qlora": { title: "参数高效微调与 QLoRA 数据通路", alt: "NF4 基座。反量化计算。低秩增量。优化器状态" },
  "rlhf-ppo-gae": { title: "RLHF 四个模型与 PPO 更新", alt: "Actor 采样。参考与奖励。Critic / GAE。PPO 裁剪" },
  "dpo-preference-opt": { title: "隐式奖励与概率双降", alt: "参考对数比。胜负间距。绝对似然。长度诊断" },
  "grpo-dapo-rlvr": { title: "组内基线与 DAPO 改动", alt: "同题多样本。独立验证。组内优势。按 token 更新" },
  "on-policy-distillation": { title: "在学生访问的前缀上蒸馏", alt: "学生采样。教师分布。KL 方向。更新学生" },
  "agentic-rl-infra": { title: "多轮轨迹与训推一致性", alt: "工具交互。动作掩码。回放与比率。权重同步" },
  "inference-stack-roadmap": { title: "推理系统的五层研习路径", alt: "从硬件访存逐层读到注意力与 KV、压缩解码、服务调度及编译与边缘部署。" },
  "gpu-roofline": { title: "存储层次与 Roofline 脊点", alt: "左图对照寄存器、共享内存、L2 和 HBM。右图展示批量增大时算术强度向 Roofline 脊点移动。" },
  "online-softmax": { title: "行扫描与在线块归约", alt: "传统稳定 Softmax 扫描三次。在线算法按块更新最大值与指数和，单独输出概率时仍需访问 logits。" },
  "flash-attention-evo": { title: "从片上分块到分段解码", alt: "依次比较片上分块融合、Hopper 异步传输与矩乘重叠，以及长 KV 分段后的加权归并。" },
  "llm-quantization": { title: "分组权重量化与计算路径", alt: "W4A16 打包权重并在计算前反量化。下方分别展示 SmoothQuant INT8 和分块 FP8 的矩阵乘法路径。" },
  "speculative-decoding": { title: "并行验证与拒绝分支", alt: "目标模型一次验证四个候选。前两个被接受，第三个从正残差分布修正采样，第四个丢弃。" },
  "pd-disaggregation": { title: "分层交接 KV 缓存", alt: "同置时另一请求的预填充会拉长相邻输出间隔。分离部署通过 RDMA 或 NVLink 把各层 KV 送入解码池。" },
  "compile-cuda-graph": { title: "逐次发射与整图重放", alt: "逐算子提交留下主机发射间隙。形状分桶后可一次回放已捕获的内核依赖图。" },
  "shm-zero-copy": { title: "像素搬运与共享槽交接", alt: "相机写入六槽共享环，队列只传槽号和长度。推理进程通过 memoryview 读取，完成后归还槽。" },
  "kv-cache-flow": { title: "提示词计算与解码缓存", alt: "预填充并行计算提示词并保存 K 和 V。解码只投影新位置，以单个查询读取历史缓存。" },
  "attention-evolution": { title: "查询头与历史表示", alt: "MHA、MQA 与 GQA 按不同粒度共享历史键值；MLA 缓存低秩潜变量与位置键。" },
  "vllm-vs-sglang": { title: "物理块与逻辑前缀", alt: "页表将三个逻辑块映射到不连续的物理页。前缀树共享系统提示词，空闲叶可按 LRU 回收。" },
};

export function MonographDiagram({ id }: { id: string }) {
  return <Plate key={id} id={id} />;
}

function Plate({ id }: { id: string }) {
  const [failed, setFailed] = useState(false);
  const [open, setOpen] = useState(false);
  const [actualSize, setActualSize] = useState(false);
  const plate = PLATES[id];
  if (!plate) return <p>尚无此图解：{id}</p>;
  const { title, alt } = plate;
  if (failed) return (
    <figure className="diagram-plate">
      <figcaption>{title}</figcaption>
      <p>{alt}</p>
    </figure>
  );
  const src = "/diagrams/" + id + ".png";
  const show = () => {
    setActualSize(false);
    setOpen(true);
  };
  return (
    <>
      <figure className="diagram-plate">
        <button
          type="button"
          className="plate-preview"
          onClick={show}
          aria-label={"放大查看：" + title}
        >
          <img
            src={src}
            alt={alt}
            width={1536}
            height={1024}
            decoding="async"
            onError={() => setFailed(true)}
          />
        </button>
        <figcaption>
          <span>{title}</span>
          <button type="button" onClick={show}>
            <Maximize2 size={14} aria-hidden="true" />
            放大查看
          </button>
        </figcaption>
      </figure>
      {open && (
        <Modal title={title} close={() => setOpen(false)}>
          <div className="plate-controls">
            <button
              onClick={() => setActualSize((v) => !v)}
              aria-pressed={actualSize}
            >
              {actualSize ? "适应窗口" : "查看原始尺寸"}
            </button>
          </div>
          <div
            className="plate-viewport"
            data-actual={actualSize}
            tabIndex={0}
            role="region"
            aria-label={title}
          >
            <img
              src={src}
              alt={alt}
              onError={() => setFailed(true)}
            />
          </div>
        </Modal>
      )}
    </>
  );
}
