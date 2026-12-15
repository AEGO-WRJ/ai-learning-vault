# 个人学习知识库 App · 系统架构设计（v0.3）

> 本文档对应 [个人学习知识库-功能需求-v0.1.md](../个人学习知识库-功能需求-v0.1.md)，由架构负责人维护，供实现与验收阶段作为统一契约。

## 1. 总体形态与技术栈

- **客户端形态**：个人桌面应用（Windows 原生 WebView2 桌面窗口 `pywebview`），本地启动 FastAPI 服务（`127.0.0.1`，自动分配或默认 `18765` 端口）并加载编译好的前端静态资源；开发与视觉验收阶段可直接通过浏览器访问同一地址。
- **后端技术栈**：Python 3.12（`uv` 管理虚拟环境与依赖）+ FastAPI + Uvicorn + Pydantic v2 + SQLite 3（WAL + FTS5 全文检索）+ `httpx` + `pypdf` + `pywebview`。
- **前端技术栈**：React 18 + TypeScript + Vite + Tailwind CSS + Lucide Icons + Markdown/KaTeX/代码高亮渲染（轻量化，无冗余重型框架）。
- **AI 引擎（优先本地 Codex）**：封装本地 `codex.exe` CLI（自动探测 PATH 及 `%APPDATA%\orca\agent-runtimes\codex\*\bin\codex.exe`，支持在设置页手动指定路径、默认模型与推理强度）。

## 2. 目录结构

```text
knowledge/
├── docs/
│   ├── ARCHITECTURE.md          # 本文档
│   └── DESIGN_SYSTEM.md         # 前端审美与交互设计规范
├── backend/
│   ├── pyproject.toml           # uv 项目依赖定义
│   ├── app/
│   │   ├── main.py              # FastAPI 入口、静态资源托管、生命周期
│   │   ├── desktop.py           # pywebview 桌面窗口启动入口
│   │   ├── config.py            # 路径、Codex 探测、安全授权范围配置
│   │   ├── db.py                # SQLite schema、FTS5 索引、迁移与连接
│   │   ├── schemas.py           # API Pydantic 请求/响应模型
│   │   ├── catalog.py           # 概念与论文元数据、历史短笔记、Thor 教学夹具
│   │   ├── monographs/          # 42 篇概念专著和 19 篇论文精读原稿
│   │   ├── taxonomy.py          # 七个专题、五条路线图与有序子专题
│   │   ├── seed.py              # 启动事务中一次性填充空库
│   │   ├── skills/              # 用户可查阅的内置整理规范
│   │   ├── services/
│   │   │   ├── codex_client.py  # Codex CLI 适配器（exec / resume / schema / sandbox）
│   │   │   ├── vault.py         # 词条、文档、证据锚点、全文检索与导入服务
│   │   │   ├── papers.py        # arXiv 自动检索、周报解析、去重合并、偏好精选
│   │   │   ├── projects.py      # 项目卡生成、本人贡献确认、待学问题挂载
│   │   │   ├── qa.py            # 主动问答（我来问）、选段上下文、问答沉淀回词条
│   │   │   ├── interview.py     # 模拟面试（AI 来问）、动态追问、复盘与短版修订
│   │   │   └── practice.py      # 算法与算子题库、真实 Python/PyTorch 沙箱执行、AI 评语
│   │   └── routers/
│   │       ├── entries.py       # 百科条目、搜索、证据原文/代码行定位、导入
│   │       ├── papers.py        # 论文精选、自动检索、周报导入、偏好反馈
│   │       ├── projects.py      # 项目卡、待学问题、项目证据关联
│   │       ├── qa.py            # 问答会话、追问、沉淀为词条片段
│   │       ├── interview.py     # 面试会话、逐题追问、提示/跳过/结束、复盘
│   │       ├── practice.py      # 练习题目、运行真实测试、获取 AI 代码评语
│   │       └── settings.py      # Codex 状态探测、授权目录管理、主题与方向配置
│   └── tests/                   # pytest 自动化测试（覆盖核心验收场景）
├── frontend/
│   ├── package.json
│   ├── vite.config.ts
│   ├── src/
│   │   ├── main.tsx
│   │   ├── App.tsx
│   │   ├── styles/tokens.css    # 设计系统 CSS 变量（浅色精密纸墨 + 护眼深色）
│   │   ├── lib/api.ts           # 强类型 API 客户端
│   │   ├── types/index.ts       # 与后端 schema 对齐的 TS 类型
│   │   ├── components/          # 共享组件（导航、证据抽屉、划词浮条、Markdown/公式/代码查看器）
│   │   └── pages/
│   │       ├── WikiHome.tsx     # 百科入口（首页、每周精选、主题目录、全文检索）
│   │       ├── EntryDetail.tsx  # 概念 / 项目 / 论文统一阅读器 + 证据侧栏 + 划词追问
│   │       ├── PapersPage.tsx   # 论文自动发现、周报导入、精选卡片与反馈偏好
│   │       ├── AskPage.tsx      # 问答·我来问（空白对话 / 锚定条目或选段追问 / 存回词条）
│   │       ├── InterviewPage.tsx# 问答·AI 来问（主题选择、逐题动态追问、复盘与跳回原文）
│   │       ├── PracticePage.tsx # 算法与算子练习（真实测试结果区与 AI 审阅意见区严格分离）
│   │       └── SettingsPage.tsx # Codex 健康检查、授权给 AI 的本地资料清单、关注方向设置
├── data/                        # 运行期用户数据（.gitignore，不提交私有记录）
│   ├── knowledge.db             # SQLite + FTS5 主库
│   ├── sources/                 # 导入的原文、PDF、周报、代码快照副本
│   └── codex_stage/             # 仅包含用户显式授权资料的只读临时投影目录
└── start-app.ps1                # 一键启动原生桌面窗口脚本
```

## 3. 数据模型与统一证据锚点（核心抽象）

所有模块共用同一套「条目 + 原文资料 + 证据锚点」模型，确保「百科 ↔ 我来问 ↔ 模拟面试 ↔ 代码练习」之间任何引用都可精确定位并支持一键返回原先阅读位置。

### 3.1 核心数据表（SQLite + FTS5）

1. **`sources`（原始资料源）**
   - `id`, `title`, `kind` (`markdown` | `pdf` | `code` | `experiment_log` | `digest` | `arxiv`), `origin_path`（本机路径或 URL）, `stored_path`（本地快照路径）, `ai_authorized` (`0/1`，用户显式授权是否可交给 Codex）, `metadata_json`, `created_at`
2. **`source_chunks`（可定位片段，供定位与检索）**
   - `id`, `source_id`, `locator_type` (`lines` | `page_paragraph` | `section` | `figure`), `locator_label`（如 `pipeline_shm.py:L42-L78`、`p.4 图3`、`exp_thor_6frame.md#L12-L26`）, `line_start`, `line_end`, `page_num`, `content`, `metadata_json`
3. **`entries`（百科条目：概念 / 项目 / 论文）**
   - `id`, `entry_type` (`concept` | `project` | `paper`), `title`, `slug`, `summary`（首屏简短解释/一句话直觉）, `tags_json`, `body_json`（按类型结构化字段，兼顾可编辑性）：
     - **concept**: `{ intuition_example, principles_md, implementation_md, formulas_md, misconceptions: [], related_project_ids: [], related_practice_ids: [] }`
     - **project**: `{ overview, personal_contribution, contribution_confirmed: bool, interview_short_pitch, key_decisions: [], experiment_conditions, results: [], limitations: [], evidence_links: [], open_questions: [] }`
     - **paper**: `{ authors, venue_or_date, arxiv_id, url, channels: [], coverage_scope: 'full_paper' | 'pdf_extracted' | 'abstract_only', why_worth_reading, what_verified, where_to_start, method_md, ablations_md, hardware, baseline, metric_scope, applicable_conditions, open_checks, user_judgment, bookmarked: bool, feedback: 'worth_reading' | 'less_like_this' | null, feedback_reason }`
   - `source_id`（主来源，可空）, `updated_at`, `created_at`
4. **`entries_fts`（FTS5 虚表）**
   - 索引 `entries.title`, `entries.summary`, `entries.body_json`, `entries.tags_json` 以及 `source_chunks.content`，支持中英文混合关键词检索（如搜「共享内存」「Softmax」「Thor」同时命中概念、项目记录与原文片段）。
5. **`evidence_links`（统一证据关联）**
   - `id`, `entry_id`, `claim_text`, `source_id`, `chunk_id`, `locator_label`, `quote_excerpt`, `evidence_status` (`verified` | `partial` | `missing_metric`)
6. **`learning_questions`（待学问题 / 曾由 AI 完成但尚未讲清的细节）**
   - `id`, `entry_id`, `source_id`, `locator_label`, `question_text`, `status` (`open` | `resolved`), `notes`, `created_at`
7. **`qa_sessions` & `qa_messages`（问答 · 我来问）**
   - 会话保存 `codex_thread_id`（用于 `codex exec resume`）、`anchor_entry_id`、`anchor_source_id`、`anchor_locator`、`anchor_quote`（从论文/代码划词发起时完整保留上下文）。
   - 每条 AI 回复除 `content_md` 外，结构化保存 `citations_json`（可点击打开对应原文段落或代码行）和 `missing_evidence_notes`（当材料缺单项计时或仅含摘要时显式标出）。
   - 支持一键把任意一轮问答编辑后「存回词条」。
8. **`interview_sessions` & `interview_turns`（问答 · AI 来问 / 模拟面试）**
   - 支持 `mode`: `project` | `paper` | `topic` | `practice`。
   - 一次问一题，保存每轮 `question`, `user_answer`, `hint_used`, `skipped`, `followup_branch`（如根据回答进入「数据流同步」或「GEMM 算子配置」）, `evaluation_json`（讲清楚的部分、缺漏、可核对的资料锚点、下次重答建议）。
   - 结束时生成结构化 `review_json`，支持查看原回答、一键跳回对应资料补学、跳转关联基础/代码题，以及原地修订项目短版自述。
9. **`practice_problems` & `practice_submissions`（算法与算子代码练习）**
   - 两类题型：`algorithm`（滑动窗口、二分、图遍历等）与 `operator`（Softmax、GEMM、Scaled Dot-Product Attention 等）。
   - 题目包含 `prompt_md`, `io_spec`, `examples_json`, `starter_code`, `hints_json`, `reference_code`, `test_suite_py`, `related_entry_ids`。
   - 提交记录**严格分离两个字段**：
     - `execution_result_json`：真实 Python/NumPy/PyTorch 子进程运行结果（每个用例的输入、期望、实测输出、通过/失败、数值误差、耗时、stdout/stderr）。
     - `ai_review_json`：Codex 阅读用户代码给出的审阅意见与追问（与测试结果在数据层和 UI 层完全独立展示）。
10. **`paper_preferences` & `paper_runs`（论文发现配置与周精选历史）**
    - 存储关注方向、重点团队、反馈历史（`worth_reading` / `less_like_this` + 理由）、每次自动检索/周报导入的候选合并记录与「每周最多 3 篇精选」结果。

## 4. 本地 Codex 接入架构（核心原则：复用额度 + 诚实边界 + 授权隔离）

### 4.1 调用方式
`backend/app/services/codex_client.py` 封装本机 `codex.exe`：
- **自动探测**：优先读取用户配置路径，其次 `PATH` 中的 `codex`，再次自动扫描 `%APPDATA%\orca\agent-runtimes\codex\*\bin\codex.exe`（取最新版本号）。
- **状态检测**：执行 `codex login status` 与 `codex --version`，在设置页清晰显示「已登录可用 / 未登录 / 找不到可执行文件」及修复指引。
- **非交互结构化调用**：
  - 新会话：`codex exec --json --sandbox read-only --skip-git-repo-check -C <authorized_stage_dir> [--model <model>] [--output-schema <schema.json>] -`（prompt 经 stdin 传入，避免 Windows 命令行长度和引号转义问题）。
  - 追问续接：`codex exec resume <thread_id> --json --skip-git-repo-check [--output-schema <schema.json>] -`。
- **用户资料授权隔离**：
  - 只有在 `sources` 中 `ai_authorized = 1` 的资料才会被投影到 `data/codex_stage/`（只读副本），Codex 仅以 `-C data/codex_stage --sandbox read-only` 运行，绝不私自扫描未授权的本地磁盘路径。
- **诚实边界 Prompt 契约**：
  - 所有 Codex 系统提示与 JSON Schema 均强制字段约束：
    - 涉及项目收益或论文指标，必须附 `citations`（`source_id` + `locator_label` + 原文摘录）；
    - 若材料只有整条链路耗时而缺少单项计时，**禁止估算归因**，必须在 `missing_evidence_notes` 与正文明确指出「现有材料缺少单项计时」；
    - 若论文仅拿到摘要，`coverage_scope` 强制标为 `abstract_only`，未报告指标填 `未报告`；
    - 代码练习评语不得伪造测试通过结果，只能针对用户代码逻辑、复杂度、数值稳定性与内存访问提问和评价。
- **优雅降级**：若 Codex 暂时离线、超时或用户处于离线演示模式，后端返回清晰明确的错误状态与原因（绝不静默伪造 AI 回答），同时保留离线可读的本地知识库、全文检索、证据定位与真实 Python 测试执行能力。
- **代理自适应与覆盖**：支持三种网络模式——`system`（默认，通过 Python `urllib.request.getproxies()` 自动读取 Windows 系统代理如 `http://127.0.0.1:7890`）、`custom`（用户在设置页手动填写代理 URL）、`direct`（禁用代理直连）。调用 `codex.exe` 子进程及 `httpx` 请求 arXiv 时统一注入对应 `HTTP_PROXY`/`HTTPS_PROXY`，并固定 `NO_PROXY=127.0.0.1,localhost` 防止本地服务回环走代理。

## 5. 真实代码运行沙箱（算法与算子练习）

- 在 `backend/app/services/practice.py` 中使用受控子进程（当前 `uv` / Python 3.12 环境，含 `numpy` 与 `torch`）执行用户提交代码与题目测试集：
  - 超时限制（默认 10s，可配置）；
  - 独立临时目录运行，捕获 stdout/stderr、每个测试用例的 `passed/failed`、大数值稳定性用例（如 Softmax 输入 `[1000.0, 1001.0, 1002.0]` 检查 `NaN/Inf` 与最大绝对误差 `max_abs_err`）与运行耗时；
  - 将结果以结构化 `execution_result` 返回前端，前端在「实际运行测试」面板渲染；用户点击「请 AI 点评代码」或提交后触发 Codex 审阅时，结果渲染在独立的「AI 代码审阅与追问」面板中，视觉与文案上严格区分。

## 6. 内置目录与空库初始化

`catalog.py` 定义内置条目的标题、摘要、分类、互链和教学证据。长篇正文从 `monographs/<id>.md` 按二级标题分段。`taxonomy.py` 决定七个专题的展示顺序，以及五个技术专题的路线图和子专题。

`seed.py` 在启动事务中检查 `app_settings`。空库一次写入 42 个概念、21 篇论文、1 个 Thor 项目、6 道练习、默认关注方向及当周的三篇精选。已有设置的库直接返回，保留编辑、删除、授权、批注和历次周选。旧库的代理设置与会话标题由 `db.py` 的列兼容检查处理。

44 个资料源包括 Thor 代码和示范实验记录、1 份周报、3 份精选摘要、19 份早期短笔记及 19 份扩展版精读。精读条目的方法和消融各有一个指向扩展版原文行范围的证据锚点。OpenVLA 和 ACT 保留摘要范围与未报告字段。Thor 的端到端对照保留完整测量范围，单步拷贝耗时标为缺少测量。

## 7. API 契约总览

- `GET /api/health` — 服务与 Codex 状态概览
- `GET /api/entries?type=&q=&tag=` / `POST /api/entries` / `GET /api/entries/{id}` / `PATCH /api/entries/{id}` / `DELETE /api/entries/{id}`
- `GET /api/sources` / `POST /api/sources/import`（支持上传 Markdown/PDF/代码/周报或指定本机路径）/ `PATCH /api/sources/{id}`（切换 `ai_authorized`）/ `GET /api/sources/{id}/content?line_start=&line_end=`
- `GET /api/papers/weekly` / `POST /api/papers/discover`（自动检索 arXiv + 合并周报 + Codex 精选最多 3 篇）/ `POST /api/papers/import-digest` / `POST /api/papers/{entry_id}/feedback` / `GET/PUT /api/papers/preferences`
- `POST /api/projects/{entry_id}/generate-card` / `POST /api/projects/{entry_id}/questions` / `PATCH /api/projects/questions/{qid}`
- `GET /api/qa/sessions` / `POST /api/qa/sessions` / `GET /api/qa/sessions/{id}` / `POST /api/qa/sessions/{id}/messages` / `POST /api/qa/sessions/{id}/save-to-entry`
- `GET /api/interviews` / `POST /api/interviews` / `GET /api/interviews/{id}` / `POST /api/interviews/{id}/respond`（支持 `action: answer | hint | skip | finish`）/ `POST /api/interviews/{id}/apply-pitch`
- `GET /api/practice/problems` / `GET /api/practice/problems/{id}` / `POST /api/practice/problems/{id}/run`（真实运行测试）/ `POST /api/practice/problems/{id}/review`（Codex 审阅与追问）
- `GET/PUT /api/settings` / `POST /api/settings/codex-check`
- `GET /api/taxonomy` — 返回 7 大专题树结构与各分支下的条目分组
- `POST /api/entries/synthesize` — 由 Codex 按完全体专著模板（基于已授权来源或用户粘贴文本）生成结构化草稿，支持预览审校后入库

## 8. 专题树与图文专著扩展（v0.2）

### 8.1 七大专题树（Topic Tree，替代单一平铺目录）
所有条目通过 `body.category_id`（及兼容旧标签自动归类）归入以下 7 个清晰主干分支，同时利用双向 `backlinks` 自动把经典论文与最新模型挂到对应基础机制节点下，消除「临时堆料区」：
1. `architecture` — **一、模型架构与核心机制**（Attention 演进 MHA/GQA/MLA/稀疏注意力、位置编码、Norm/FFN/MoE）
2. `multimodal-vla` — **二、多模态与 VLA 架构**（ViT 动态分辨率、PatchMerger、MLP vs Q-Former、具身动作分块）
3. `inference` — **三、推理系统与底层加速**（KV Cache 与 Prefill/Decode、FlashAttention/Online Softmax、vLLM vs SGLang、零拷贝 IPC）
4. `distributed` — **四、分布式计算与训练**（DP/ZeRO/FSDP、TP Megatron-LM、PP 1F1B、EP MoE、CP/SP）
5. `post-training` — **五、后训练与对齐**（SFT、PEFT/LoRA、RLHF/PPO/DPO/GRPO/OPD）
6. `papers-models` — **六、经典论文与模型演化线**（经典里程碑论文精读与模型家族对比，与前五大技术分支双向互通）
7. `projects` — **七、个人项目与实战**（个人项目卡、证据锚点、待学问题与关联算子练习）

### 8.2 完全体图文专著字段（`concept` body 扩展）
在保留原有字段兼容性的基础上，完全体概念条目支持：
- `category_id`: 归属专题树分支 ID；
- `diagram_spec`: 可选内嵌结构化工程图标识或 Mermaid/SVG 定义（支持正文 ` ```mermaid ` 围栏及高质量自定义工程 SVG 图件）；
- `recent_models_md`: **近期主流模型中的演化与取舍**（结合 DeepSeek / Qwen / Kimi / GLM / MiniMax / OpenVLA 等近期架构选型，明确区分公开报告/源码证据与待核实细节）；
- 正文支持行内词条链接语法 `[[entry_id]]` 或 `[[entry_id|显示文案]]`，前端自动渲染为可点击站内互跳链接。

### 8.3 Codex 按完全体模板整理草稿（`POST /api/entries/synthesize`）
- 输入：`{ title_hint?, category_id, entry_type, source_ids?: string[], raw_text?: string }`。
- 授权约束：若传入 `source_ids`，仅允许使用 `ai_authorized = 1` 的来源（未授权来源返回 403/422 并给出清晰授权提示）；用户直接粘贴的 `raw_text` 视为本次显式授权输入。
- 输出：返回结构化未入库草稿（含 `title`, `summary`, `tags`, `body` 完整字段、`mermaid` 图解块、`citations` 与 `honesty_notes`），由用户在预览弹窗中核对、修改后再调用 `POST /api/entries` 正式入库。

## 9. 内置知识整理 Skill 与自由对话收录闭环（v0.3）

### 9.1 内置 Skill 注册表（`backend/app/skills/*.md`）
将知识整理与论文精读方法论作为可查阅、可复用的内置 Skill 固化在 `backend/app/skills/` 目录中（YAML frontmatter + 完整 Markdown 规范），通过统一接口暴露给前端与 Codex：
1. `concept-monograph` — **概念专著整理 Skill**：从对话回答或资料扩展为完整专著（具体数值反例直觉、多子节原理与对比表、KaTeX 公式推导与算例、可运行 PyTorch/Python 骨架代码、近期模型演化、5–6 条面试深挖误区、Mermaid 架构图，以及自动匹配 7 大专题树归属与库内 `[[entry_id|显示文案]]` 互链）。
2. `paper-deep-dive` — **论文深度精读 Skill**：整理为完整论文精读卡（三问导读、硬件/基线/指标范围表、痛点与机制拆解、关键图表精读指南、实验消融与局限/面试深挖；仅拿到摘要或对话转述时严格标 `abstract_only` 且未报告项写 `未报告`）。
3. `knowledge-expand-update` — **已有词条扩充 Skill**：基于对话新洞察，向指定已有条目生成增量补充小节（如补充近期模型演化、工程细节或面试误区）并返回可审校的合并预览，不覆盖用户既有内容。

### 9.2 API 契约扩展
- `GET /api/skills` — 列出全部内置 Skill（含 `id`, `name`, `description`, `entry_type`, `mode`, `prompt_md`）。
- `POST /api/skills/{skill_id}/run` — 执行指定 Skill，输入支持 `{ session_id?, message_ids?, raw_text?, source_ids?, title_hint?, category_id?, subtopic_id?, target_entry_id?, auto_save? }`；后端自动注入现有词条目录索引以实现精准自动归类与零断链互跳，并对未授权 `source_ids` 维持 403 边界保护。
- `POST /api/entries/{key}/merge-expansion` — 将 `knowledge-expand-update` Skill 产出的审校后增量内容安全合并入已有词条。

### 9.3 自由对话提问模式（`我来问` 升级）
- `qa_sessions` 新增可选 `title` 字段（首轮提问自动生成可读会话标题，不再全部显示「空白对话」）。
- 空白自由对话（无锚定本地项目/来源）允许 Codex 使用通用大模型/推理/系统知识清晰作答，同时诚实区分「通用技术解释」与「本地已授权核验资料」；有锚定本地项目/来源的对话继续严守证据引用与缺失单项计时提示。

## 10. 模型状态、Token 消耗与 Codex 额度遥测（v0.4）

### 10.1 真实遥测来源与诚实原则
- **每次调用 Token 消耗**：`CodexClient.run_turn()` 从 `codex.exe exec --json` 的 `turn.completed` 事件解析基础 `usage`（`input_tokens`、`cached_input_tokens`、`output_tokens`），并在存在对应 `$CODEX_HOME/sessions/.../*<thread_id>.jsonl` 时补齐实际执行的 `model`、`reasoning_output_tokens`、`total_tokens` 与 `model_context_window`，以及本次调用耗时 `duration_ms`。禁止伪造未上报的 token 数或额度百分比。
- **全局 Codex 额度（Rate Limits）**：按只读方式扫描本地 `$CODEX_HOME/sessions/` 最新会话遥测中的 `event_msg(type="token_count").rate_limits`（含 `plan_type`、`primary` / `secondary` 窗口的 `used_percent`、`window_minutes`、`resets_at` 与 `credits`），返回真实剩余百分比与重置时间；若本地尚未有 Codex 遥测记录则返回 `null` 并诚实提示「暂无额度记录」。

### 10.2 数据持久化与 API 契约
- 新增 `ai_usage_events` 表记录每次 Codex 调用：`id`, `feature`, `ref_id`, `model`, `reasoning_effort`, `input_tokens`, `cached_input_tokens`, `output_tokens`, `reasoning_tokens`, `total_tokens`, `duration_ms`, `created_at`。
- `qa_messages` 与 `interview_turns` 安全补充 `usage_json` 列（老库自动 `ALTER TABLE` 兼容），`practice_submissions.ai_review_json` 内附带 `usage`，使历史消息、面试追问/提示/复盘与代码点评均可持久回看每轮模型与 token 消耗。
- 新增 `GET /api/usage`：返回 `active_model`、`configured_model`、`reasoning_effort`、`quota`、`totals`（`today` / `all_time`）与 `recent`（最近 10 次调用明细）。
- 所有触发 Codex 思考/提示的接口响应（问答、内置 Skill、项目草稿整理、面试开题/追问/提示/复盘、代码审阅、每周论文发现、项目卡刷新）均附带当次 `usage` 对象。

### 10.3 全局与局部 UI 展示规范
- **全局侧栏状态卡（`AppShell.tsx`）**：左侧栏底部工作空间上方常驻精简的「模型与额度」卡片，使用等宽 `tabular-nums` 展示当前使用模型（如 `gpt-6.2-sol` 或 `Codex 默认`）、实时额度进度条（如 `周额度 剩余 81%`，如有 5 小时窗口同步展示）及今日累计 token；点击弹出详情面板查看各窗口重置时间、今日/累计明细与最近调用记录，并可直达 `/settings` 切换模型。
- **思考与结果处全覆盖**：封装通用 `<AiThinking />`（思考中显示当前模型与已耗时）与 `<UsageChip />`（结果处以克制等宽芯片展示模型与 token 消耗，悬停显示输入/缓存/输出/思考/耗时拆解），覆盖「我来问」、Skill 收录与草稿整理、「AI 来问」（首题/追问/提示/复盘）、代码练习 AI 点评、每周论文检索与项目卡刷新。

## 11. 成长经验值、三大属性、技术技能树与真实面试记录簿（v0.5）

### 11.1 等级、三大核心属性与防刷机制
- **总等级**：采用前期正反馈明显、后期稳步递增的经验曲线 `next_xp(lv) = round(120 * lv^1.35 / 10) * 10`，搭配克制务实的成长阶段称谓（`起步探索者` → `实证践行者` → `系统攻坚者` → `架构判断者` → `主线构建者`）。
- **三大核心属性**（各自维护独立经验与子等级）：
  1. `theory`（**理论洞察**）：词条/论文标记已掌握、内置 Skill 新建/扩充词条、论文个人判断、问答沉淀回词条。
  2. `engineering`（**工程实现**）：算子/算法真实实测 AC（首通高奖、后续每日迭代轻奖）、代码 AI 审阅、项目卡贡献确认（需具备真实证据锚点）。
  3. `interview`（**面试实战**）：AI 模拟面试完成复盘、真实面试上场记录、真实面试考题复盘与通过/Offer 里程碑。
- **反刷分与诚实激励**：每条 `xp_events` 通过唯一 `dedupe_key` 严格去重（取消再勾选已掌握不重复加分、修改状态不重复领里程碑）；真实面试**未通过绝不扣分**，只要敢上场记录并整理真题卡壳点即可获得高额实战经验。

### 11.2 新增表结构与 API 契约
- 新增 `xp_events`、`entry_mastery`、`real_interviews`、`real_interview_questions` 四张 SQLite 表（老库自动安全建表，历史已有用户实测/面试/非预置词条按规则一次性回算，绝不为 64 条预置种子刷分）。
- `GET /api/growth`：返回总等级、三大属性等级、**技术技能树**（5 大技术分支按子专题层级展开 + 第 6 分支「算法与算子实现」，每节点带 `mastered` / `in_progress` / `unstarted` 真实状态）、最近 30 条经验流水与完整公开规则表。
- `POST /api/entries/{key}/mastery`：切换词条/论文掌握状态，首次点亮结算 `+25 XP (theory)`。
- `/api/real-interviews` 与 `/api/real-interviews/{id}/questions`：完整 CRUD + 自动结算上场经验、里程碑经验与真题复盘经验，并支持把任意卡壳真题一键转入「我来问」「AI 模拟重练」或「内置 Skill 收录」。
