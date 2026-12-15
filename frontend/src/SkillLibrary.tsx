import { useState } from "react";
import { BookOpen } from "lucide-react";
import { useLoad } from "./api";
import { Loading, MD, Modal } from "./ui";

export type SkillId =
  | "concept-monograph"
  | "paper-deep-dive"
  | "knowledge-expand-update";
export type Skill = {
  id: SkillId;
  name: string;
  tagline: string;
  prompt_md: string;
  mode: "create" | "update";
  entry_type: string;
};

export function SkillLibrary({ capture }: { capture?: (id: SkillId) => void }) {
  const data = useLoad<Skill[]>("/skills");
  const [inspected, inspect] = useState<Skill>();
  return (
    <section className="skill-library">
      <h3>
        <BookOpen size={16} /> 内置整理 Skill
      </h3>
      {!data?.value && <Loading error={data?.error} />}
      {data?.value?.map((skill) => (
        <div key={skill.id} className="skill-rule">
          <strong>{skill.name.replace(" Skill", "")}</strong>
          <p>{skill.tagline}</p>
          <div className="skill-rule-links">
            <button
              onClick={() => inspect(skill)}
              aria-label={skill.name + " 查看规范"}
            >
              查看规范
            </button>
            {capture && (
              <button onClick={() => capture(skill.id)}>从整段对话触发</button>
            )}
          </div>
        </div>
      ))}
      {inspected && (
        <Modal title={inspected.name + " 规范"} close={() => inspect(undefined)}>
          <div className="skill-spec">
            <MD>{inspected.prompt_md}</MD>
          </div>
        </Modal>
      )}
    </section>
  );
}
