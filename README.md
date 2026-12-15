<img src="assets/app-icon.svg" alt="研习手记图标" width="72" height="72">

# 研习手记 · AI Learning Vault

**[在线浏览交互展示站](https://aego-wrj.github.io/ai-learning-vault/)** · [本地启动](#快速启动) · [界面预览](#界面预览) · [开发与测试](#开发与测试) · v0.5.0

在 Windows 本地读懂一篇论文，跑通一个算子，再用自己的话讲清楚。研习手记把图文专著、证据原文、Codex 问答和面试复盘放进同一个 SQLite 知识库。

![学习案头，查看每周论文精选和项目手记](assets/screenshots/home-light.png)

## 六个学习模块

| 模块 | 可以做什么 |
| --- | --- |
| 专题知识库 | 沿模型架构、多模态与 VLA、推理加速、分布式训练、后训练五条路线学习，交叉查阅经典论文与个人项目。支持全文检索、词条互链与划词追问。 |
| 每周论文发现 | 合并 arXiv 检索和导入的周报，每周精选最多三篇。先看为什么值得读、验证了什么、从哪里读起，再反馈阅读偏好。 |
| 我来问 | 自由提问或携带选段追问。用三份 [Markdown Skill](backend/app/skills/) 把回答整理为专著、精读或增量补充。 |
| 面试工作台 | 逐题模拟、提示和复盘。记录真实面试，将卡壳真题转入问答、模拟重练或 Skill 收录。 |
| 算法与算子练习 | 在本机 Python 子进程执行测试，查看用例输出、最大绝对误差与耗时。另行请求 Codex 审阅代码和追问。 |
| 成长与技能树 | 查看总等级、理论洞察、工程实现和面试实战三项属性，展开六个技能分支。模型与额度面板可查每轮 Token 和本地额度快照。 |

首次启动空库会载入 **64 条内容**（42 个概念、21 篇论文、1 个教学项目）和 6 道练习。配套 [47 张工程图解](frontend/public/diagrams/) 均为 1536×1024。论文中有 19 篇扩展精读，OpenVLA 和 ACT 仅收录摘要。已有资料库跳过初始化。

## 快速启动

准备 Windows 10/11、Git、Python 3.12、uv、Node.js（20.19.x 或 22.12 及以上）、npm 和 WebView2。可选的 AI 功能需要已登录的本地 Codex CLI。

在 Windows PowerShell 中首次执行以下命令。前端构建通过 `cmd.exe` 串联，兼容 Windows PowerShell 5.1。

```powershell
git clone https://github.com/AEGO-WRJ/ai-learning-vault.git
Set-Location ai-learning-vault
Push-Location frontend
cmd.exe /d /c "npm.cmd ci && npm.cmd run build"
Pop-Location
uv venv --python 3.12 backend/.venv
uv pip install --python backend/.venv/Scripts/python.exe numpy
.\start-app.ps1
```

启动脚本会安装后端依赖并打开桌面窗口。以后在仓库根目录运行 `.\start-app.ps1` 即可。练习运行器需要 NumPy，上面的命令已安装。若要提交 PyTorch 实现，请在同一虚拟环境中另装与本机匹配的 PyTorch。

## 界面预览

### 从图解读到实现

先看 MHA、MQA、GQA 与 MLA 的结构差异，再对照算例、公式和实现。

![Attention 演进专著与工程图解](assets/screenshots/monograph-light.png)

### 成长与真实面试

每场真实面试记录一次 **+120 XP**，未通过也保留经验。经验事件按 `dedupe_key` 去重。技能树标出已掌握、学习中和未开始的节点。

![深色模式下的三项属性与六分支技能树](assets/screenshots/growth-dark.png)

复盘时保留原题和卡壳点，写下下一次准备怎样回答。

![真实面试记录簿与真题复盘](assets/screenshots/real-interviews-light.png)

### 自由问答与整理 Skill

从一次回答生成[概念专著](backend/app/skills/concept-monograph.md)或[论文精读](backend/app/skills/paper-deep-dive.md)，也可以[追加小节](backend/app/skills/knowledge-expand-update.md)到旧词条。审校时可核对 `[[attention-evolution|Attention 演进]]` 这样的站内链接。

![我来问，查看对话、整理入口与模型额度](assets/screenshots/ask-dark.png)

### 验证自己的实现

实测结果保存在 `execution_result_json`，AI 评语和追问保存在 `ai_review_json`。两者在界面中独立展示。练习会实际执行提交的 Python 代码，请只运行自己信任的代码。

![算法与算子练习的代码编辑、运行测试和独立 AI 审阅](assets/screenshots/practice-light.png)

## 数据、授权与证据

- **本地存储**　默认使用 `data/knowledge.db` 和 `data/sources/`。启动前可设置 `KNOWLEDGE_DATA_DIR` 切换资料库。Git 忽略默认数据目录，展示站仅使用静态页面、图标、截图和指定图解。
- **逐条授权**　只有 `ai_authorized = 1` 的资料会投影到 `data/codex_stage/`。新会话使用 `codex.exe exec --sandbox read-only`，长提示经标准输入传递。撤销授权会移除投影并重置线程。
- **联网边界**　阅读、检索和本机测试可离线使用。arXiv 检索和 Codex 服务可能联网，提交给 Codex 的问题、粘贴内容和授权上下文会交由所配置的模型处理。
- **可核对的指标**　项目收益和论文指标通过 `source_id` 与 `locator_label` 定位到原文。Thor 教学示例缺少单项计时，无法把端到端差值归给单步拷贝。仅有摘要的论文标为 `abstract_only`，缺失指标显示「未报告」。
- **用量与额度**　从 Codex 事件和本地会话日志读取输入、缓存、输出与推理 Token。额度来自 `rate_limits` 快照，没有记录时不推算余额。

## 架构与目录

桌面窗口加载本机 FastAPI 提供的静态前端。接口、数据模型和交互约定见[系统架构](docs/ARCHITECTURE.md)与[设计系统](docs/DESIGN_SYSTEM.md)。

| 路径 | 职责 |
| --- | --- |
| [start-app.ps1](start-app.ps1)、[desktop.py](backend/app/desktop.py) | PyWebView / WebView2 窗口和本机服务启动 |
| [backend/app/](backend/app/) | FastAPI、SQLite WAL、FTS5 全文检索与证据定位 |
| [catalog.py](backend/app/catalog.py)、[taxonomy.py](backend/app/taxonomy.py)、[monographs/](backend/app/monographs/) | 目录元数据、专题学习顺序和 61 篇 Markdown 原稿 |
| [backend/app/services/](backend/app/services/) | 本地 Codex CLI 适配、遥测、练习子进程与经验结算 |
| [frontend/src/](frontend/src/) | React 18、TypeScript、Vite、KaTeX 与 Mermaid |
| [site/](site/)、[pages.yml](.github/workflows/pages.yml) | 静态展示站与 GitHub Pages 部署工作流 |

## 开发与测试

完成首次启动后，在仓库根目录运行以下检查。

```powershell
Push-Location backend
.\.venv\Scripts\python.exe -X utf8 -m pytest -q
Pop-Location

Push-Location frontend
npx.cmd tsc --noEmit
npm.cmd run build
Pop-Location
```

开发时在两个 PowerShell 窗口分别启动后端与前端。Vite 会把 `/api` 转发到本机 18765 端口。

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 18765
```

```powershell
Set-Location frontend
npm.cmd run dev
```

单独预览展示站可直接打开 [site/index.html](site/index.html)，或从仓库根目录运行 `node site/assemble.mjs` 后打开 `_site/index.html`，检查与 Pages 相同的静态文件。无需安装 npm 依赖。

## 许可

[MIT License](LICENSE) · Copyright (c) 2026 AEGO-WRJ
