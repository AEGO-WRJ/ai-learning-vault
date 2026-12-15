export type Kind = "concept" | "project" | "paper";
export const kinds: Record<Kind, string> = {
  project: "项目",
  concept: "概念",
  paper: "论文",
};
export type Citation = {
  source_id: string;
  locator_label: string;
  quote_excerpt?: string;
  claim_text?: string;
  line_start?: number;
  line_end?: number;
  page_num?: number;
};
export type Chunk = Citation & {
  id: string;
  content: string;
  line_start: number;
  line_end: number;
};
export type Source = {
  id: string;
  title: string;
  kind: string;
  ai_authorized: number;
  origin_path: string | null;
  locator_summary?: string;
  matching_chunks?: Chunk[];
};
export type Question = {
  id: string;
  question_text: string;
  status: string;
  notes: string;
  source_id: string | null;
  locator_label: string | null;
};
export type Claim = Partial<Citation> & {
  claim_text: string;
  citations?: Citation[];
};
export type Answer = {
  usage?: Usage | null;
  content_md: string;
  citations: Citation[];
  missing_evidence_notes: string[];
};
export type Branch = {
  id: string;
  title: string;
  description: string;
  entries: EntryRef[];
  roadmap_diagram_id: string | null;
  sections: {
    id: string;
    title: string;
    subtitle: string;
    entries: EntryRef[];
  }[];
  linked_papers: (EntryRef & { arxiv_id: string | null })[];
};
export interface EntryBody {
  category_id?: string;
  subtopic_id?: string;
  order?: number;
  diagram_id?: string;
  diagram_mermaid?: string;
  recent_models_md?: string;
  honesty_notes?: string[];
  intuition_example?: string;
  principles_md?: string;
  implementation_md?: string;
  formulas_md?: string;
  misconceptions?: string[];
  related_paper_ids?: string[];
  related_entry_ids?: string[];
  related_project_ids?: string[];
  related_practice_ids?: string[];
  overview?: string;
  personal_contribution?: string;
  contribution_confirmed?: boolean;
  interview_short_pitch?: string;
  key_decisions?: Claim[];
  experiment_conditions?: string;
  results?: Claim[];
  limitations?: string[];
  authors?: string;
  venue_or_date?: string;
  arxiv_id?: string;
  url?: string;
  channels?: string[];
  coverage_scope?: string;
  why_worth_reading?: string;
  what_verified?: string;
  where_to_start?: string;
  method_md?: string;
  ablations_md?: string;
  hardware?: string;
  baseline?: string;
  metric_scope?: string;
  applicable_conditions?: string;
  open_checks?: string[];
  user_judgment?: string;
  bookmarked?: boolean;
  feedback?: string;
  feedback_reason?: string;
  saved_qa?: (Answer & { question: string; id: string })[];
}
export type EntryRef = {
  id: string;
  title: string;
  entry_type: Kind;
  summary: string;
};
export type Entry = EntryRef & {
  mastered?: boolean;
  related_entries?: EntryRef[];
  backlinks?: EntryRef[];
  tags: string[];
  source_id: string | null;
  body: EntryBody;
  evidence_links?: Citation[];
  open_questions?: Question[];
};
export type Weekly = {
  usage?: Usage | null;
  week: string;
  picks: Entry[];
  discovery_warning?: string;
};
export type Health = {
  available: boolean;
  logged_in: boolean;
  version?: string;
  path?: string;
  login_status?: string;
  error?: string;
};
export type Preferences = {
  focus_directions: string[];
  target_teams: string[];
};
export type Settings = Preferences & {
  codex_path: string | null;
  default_model: string | null;
  reasoning_effort: string | null;
  proxy_mode: "system" | "custom" | "direct";
  proxy_url: string | null;
  detected_system_proxy: string | null;
};
export type Anchor = {
  anchor_entry_id?: string | null;
  anchor_source_id?: string | null;
  anchor_locator?: string | null;
  anchor_quote?: string | null;
};
export type QA = Anchor & {
  session_tokens?: number | null;
  id: string;
  title?: string | null;
  message_count?: number;
  created_at: string;
  messages: (Answer & { id: string; role: string })[];
};
export type Mode = "project" | "paper" | "topic" | "practice" | "free";
export type Turn = {
  usage?: (Usage & { hint_usage?: Usage; hints?: Usage[] }) | null;
  id: string;
  question: string;
  followup_branch: string;
  user_answer: string;
  hint: string;
  skipped: boolean;
  evaluation?: Answer;
};
export type Interview = {
  id: string;
  mode: Mode;
  entry_id: string | null;
  problem_id: string | null;
  topic: string;
  status: string;
  created_at: string;
  turns: Turn[];
  review?: Answer & {
    strengths: string[];
    gaps: string[];
    retry_questions: string[];
    interview_short_pitch: string;
    related_practice_ids: string[];
  };
};
export type Problem = {
  id: string;
  title: string;
  category: string;
  prompt_md: string;
  io_spec: string;
  examples: { input: unknown; expected: unknown }[];
  starter_code: string;
  reference_code: string;
  hints: string[];
};
export type Result = {
  passed: boolean;
  elapsed_ms: number;
  timed_out: boolean;
  stdout: string;
  stderr: string;
  max_abs_err: number | null;
  cases: {
    input: unknown;
    expected: unknown;
    actual: unknown;
    passed: boolean;
    max_abs_err: number | null;
    error?: string;
  }[];
};
export type Submission = {
  id: string;
  code: string;
  execution_result: Result | null;
  ai_review: {
    usage?: Usage;
    review_md: string;
    followup_question: string;
  } | null;
};
export const sourceKinds: Record<string, string> = {
  markdown: "Markdown 笔记",
  pdf: "PDF 论文",
  code: "代码",
  experiment_log: "实验记录",
  digest: "周报",
  arxiv: "arXiv 摘要",
};

export type Usage = {
  model?: string | null;
  reasoning_effort?: string | null;
  duration_ms?: number | null;
  input_tokens: number | null;
  cached_input_tokens: number | null;
  output_tokens: number | null;
  reasoning_tokens: number | null;
  total_tokens: number | null;
};
export type QuotaWindow = {
  used_percent: number;
  remaining_percent: number;
  window_minutes: number | null;
  resets_at?: number | null;
};
export type QuotaInfo = {
  plan_type?: string | null;
  observed_at?: string | null;
  primary?: QuotaWindow | null;
  secondary?: QuotaWindow | null;
  credits?: {
    has_credits: boolean;
    unlimited: boolean;
    balance?: string | null;
  } | null;
};
export type UsageBucket = Pick<
  Usage,
  | "input_tokens"
  | "cached_input_tokens"
  | "output_tokens"
  | "reasoning_tokens"
  | "total_tokens"
> & { calls: number };
export type UsageEvent = Usage & {
  id: string;
  feature: string;
  created_at: string;
};
export type UsageSummary = {
  active_model?: string | null;
  configured_model?: string | null;
  observed_model?: string | null;
  reasoning_effort?: string | null;
  quota?: QuotaInfo | null;
  totals: { today: UsageBucket; all_time: UsageBucket };
  recent: UsageEvent[];
};

export type AttributeId = "theory" | "engineering" | "interview";
export type XpEvent = { ref_exists?:number; id:string; attribute:AttributeId; action:string; amount:number; label:string; ref_type:string; ref_id:string; created_at:string };
export type XpAward = Omit<XpEvent,"created_at"> & {attribute_name:string; total_xp:number; level:number; title:string; leveled_up:boolean};
export type LevelProgress = {level:number; total_xp:number; current_level_xp:number; next_level_xp:number; progress_percent:number};
export type AttributeProgress = LevelProgress & {id:AttributeId; name:string};
export type SkillTreeNode = {id:string; kind:"concept"|"practice"; title:string; summary:string; route:string; status:"mastered"|"in_progress"|"unstarted"};
export type SkillTreeSection = {id:string; title:string; nodes:SkillTreeNode[]};
export type SkillTreeBranch = {id:string; title:string; mastered_count:number; total_count:number; sections:SkillTreeSection[]};
export type GrowthSummary = LevelProgress & {title:string; attributes:AttributeProgress[]; skill_tree:SkillTreeBranch[]; stats:Record<string,number>; recent_events:XpEvent[]; rules:{action:string; attribute:AttributeId; label:string; amount:number; amounts:string; condition:string}[]};
export type RealInterviewQuestion = {id:string; question_text:string; my_answer_summary:string; stuck_point:string; improvement_note:string; status:"open"|"reviewed"; linked_entry_id:string|null};
export type InterviewOutcome = "in_progress"|"passed"|"rejected"|"withdrawn"|"offer";
export type RealInterview = {id:string; company:string; role:string; round_name:string; interview_date:string; status:InterviewOutcome; focus_branch:string; summary_notes:string; linked_entry_ids:string[]; question_count:number; reviewed_count:number; xp_earned:number; questions:RealInterviewQuestion[]};
