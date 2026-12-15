# Project Rules (个人学习知识库 App)

1. **Architecture & Design Source of Truth**:
   - Always follow [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for data models, API contracts, Codex CLI adapter, and local storage isolation.
   - Always follow [docs/DESIGN_SYSTEM.md](docs/DESIGN_SYSTEM.md) and [.agents/skills/frontend-design/SKILL.md](.agents/skills/frontend-design/SKILL.md) for all frontend UI/UX implementation. Avoid AI-slop defaults (no warm cream `#F4F1EA` + terracotta `#D97757`, no identical shadowed SaaS card grids, no ALL-CAPS eyebrows, no `→` appended to buttons).
2. **Product Honesty & Evidence Invariants**:
   - Every claim about a project's speedup or paper metric must link to verifiable evidence anchors (`source_id` + `locator_label`).
   - When experiment logs lack per-stage timing, never fabricate attribution—explicitly state the missing single-stage measurement.
   - When only a paper abstract is available, mark scope as `abstract_only` and show `未报告` for unreported metrics.
   - In code practice, strictly separate **real Python/PyTorch execution results** from **Codex AI code review & follow-up questions** in both data schema and UI.
3. **Codex Authorization Boundary**:
   - Only project files/sources explicitly authorized by the user (`ai_authorized = 1`) into `data/codex_stage/` when invoking `codex.exe --sandbox read-only`.
4. **Windows Compatibility**:
   - Target Windows 10/11 PowerShell cleanly. Pass long prompts to `codex.exe` via stdin (`-`) instead of shell arguments, and handle UTF-8 cleanly across SQLite, FastAPI, and subprocesses.
5. **Verification**:
   - Keep `pytest` tests green in `backend/tests/` and `npm run build` / TypeScript typecheck clean in `frontend/`.
