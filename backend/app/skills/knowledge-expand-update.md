---
id: knowledge-expand-update
name: 已有词条扩充 Skill
tagline: 把追问中的新推导、反例或证据补进指定词条。
entry_type: existing
mode: update
---
## 对照目标原稿

先读 target_entry_id、条目类型、已有字段与可用正文。找到本轮回答提供的真正增量，例如新的适用条件、能复算的反例、一段工程实现，或尚缺的实验对照。若只能看到结构或已有材料不足，说明证据边界。已存在的结论不重复添加。

## 生成可逐项审校的补丁

概念的原理、公式、近期模型、实现使用 append_principles_md、append_formulas_md、append_recent_models_md、append_implementation_md；论文的方法和消融使用 append_method_md、append_ablations_md。正文从合适的三级小节开始；先交代新增结论所需的假设，再给推导、算例或证据。对仅摘要论文，实验细节缺失时将核查问题放入 add_open_checks。

补充的误区、待核验问题、标签与关联 ID 分别放入 add_misconceptions、add_open_checks、add_tags 和 add_related_*_ids。若现有图为空且新内容确需图解，才给 diagram_mermaid。项目条目可补充核查问题与关联资料，保留本人贡献、项目结果和证据记录。不得生成替换、删除、重命名、重排旧段落或改写收藏和已保存问答的指令；没有增量的字段留空。

## 互链与诚实审校

用 `[[entry_id|显示文案]]` 指向目录中实际存在的相关条目。区分通用技术推理、来自对话的转述、由授权原文直接支持的结论。项目实测与论文指标逐项对应真实 source_id、locator_label 和原文片段。将缺少单项计时、尚需复现的数值或只读了摘要的限制写在 honesty_notes。最终只返回符合约定结构的补丁、引用和诚信说明。
