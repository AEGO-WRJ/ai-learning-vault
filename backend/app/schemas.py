from datetime import date
from .taxonomy import BRANCHES
from typing import Annotated, Literal
from pydantic import AfterValidator, BaseModel, ConfigDict, Field

Kind = Literal["markdown", "code", "pdf", "digest", "arxiv", "experiment_log"]
EntryType = Literal["concept", "project", "paper"]


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def validate_links(body):
    if "category_id" in body and (
        not isinstance(body["category_id"], str) or body["category_id"] not in BRANCHES
    ):
        raise ValueError("未知的归属专题")
    for field in (
        "related_paper_ids",
        "related_entry_ids",
        "related_project_ids",
        "related_practice_ids",
    ):
        if field in body and not (
            isinstance(body[field], list)
            and all(isinstance(key, str) for key in body[field])
        ):
            raise ValueError(f"{field} 必须是字符串数组")
    return body


EntryBody = Annotated[dict, AfterValidator(validate_links)]


class DraftCitation(Model):
    source_id: str
    locator_label: str
    quote_excerpt: str = Field(min_length=1)


class Entry(Model):
    skill_id: Literal["concept-monograph", "paper-deep-dive"] | None = None
    citations: list[DraftCitation] = []
    entry_type: EntryType
    title: str = Field(min_length=1)
    summary: str = ""
    tags: list[str] = []
    body: EntryBody = {}
    source_id: str | None = None
    slug: str | None = None


class EntryEdit(Model):
    title: str | None = Field(default=None, min_length=1)
    summary: str | None = None
    tags: list[str] | None = None
    body: EntryBody | None = None
    source_id: str | None = None


class Authorization(Model):
    ai_authorized: bool


class SourceImport(Model):
    path: str
    title: str | None = None
    kind: Kind | None = None
    ai_authorized: bool = False


class Evidence(Model):
    source_id: str
    locator_label: str
    claim_text: str
    quote_excerpt: str
    evidence_status: Literal["verified", "partial", "missing_metric"] = "verified"


class Question(Model):
    question_text: str = Field(min_length=1)
    source_id: str | None = None
    locator_label: str | None = None
    notes: str = ""


class QuestionEdit(Model):
    status: Literal["open", "resolved"] | None = None
    question_text: str | None = None
    notes: str | None = None


class Anchor(Model):
    anchor_entry_id: str | None = None
    anchor_source_id: str | None = None
    anchor_locator: str | None = None
    anchor_quote: str | None = None


class Message(Model):
    content_md: str = Field(min_length=1)


class SkillRunRequest(Model):
    session_id: str | None = None
    message_ids: list[str] = []
    raw_text: str = ""
    source_ids: list[str] = []
    title_hint: str = ""
    category_id: str = "auto"
    subtopic_id: str | None = None
    target_entry_id: str | None = None
    auto_save: bool = False


class ExpansionPatch(Model):
    append_principles_md: str = ""
    append_formulas_md: str = ""
    append_recent_models_md: str = ""
    append_implementation_md: str = ""
    append_method_md: str = ""
    append_ablations_md: str = ""
    add_misconceptions: list[str] = []
    add_open_checks: list[str] = []
    add_tags: list[str] = []
    add_related_entry_ids: list[str] = []
    add_related_paper_ids: list[str] = []
    add_related_practice_ids: list[str] = []
    diagram_mermaid: str = ""


class ReviewedExpansion(ExpansionPatch):
    honesty_notes: list[str] = []
    citations: list[DraftCitation] = []


class Save(Model):
    entry_id: str
    message_id: str
    content_md: str = Field(min_length=1)


class Interview(Model):
    mode: Literal["project", "paper", "practice", "topic", "free"]
    entry_id: str | None = None
    problem_id: str | None = None
    topic: str | None = None


class Respond(Model):
    action: Literal["answer", "hint", "skip", "finish"]
    answer: str = ""


class Pitch(Model):
    interview_short_pitch: str = Field(min_length=1)


class Contribution(Model):
    personal_contribution: str
    contribution_confirmed: bool


class Submission(Model):
    code: str = Field(min_length=1, max_length=100000)


class Review(Submission):
    submission_id: str | None = None


class Preferences(Model):
    focus_directions: list[str] = []
    target_teams: list[str] = []


class Settings(Model):
    proxy_mode: Literal["system", "custom", "direct"] = "system"
    proxy_url: str | None = None
    codex_path: str | None = None
    default_model: str | None = None
    reasoning_effort: Literal["minimal", "low", "medium", "high", "xhigh"] | None = None
    focus_directions: list[str] | None = None
    target_teams: list[str] | None = None


class Feedback(Model):
    bookmarked: bool | None = None
    feedback: Literal["worth_reading", "less_like_this"] | None = None
    reason: str | None = None


class Digest(Model):
    title: str = "具身智能周报"
    content: str
    ai_authorized: bool = False


class SynthesizeRequest(Model):
    title_hint: str = ""
    category_id: str = "architecture"
    entry_type: EntryType = "concept"
    source_ids: list[str] = []
    raw_text: str = ""

class MasteryUpdate(Model):
    mastered: bool


NonBlank = Annotated[str, Field(pattern=r"\S")]
InterviewStatus = Literal["in_progress", "passed", "rejected", "withdrawn", "offer"]
RoundName = Literal["一面", "二面", "三面", "终面", "HR面", "组会答辩"]


class RealQuestionCreate(Model):
    question_text: NonBlank
    my_answer_summary: str = ""
    stuck_point: str = ""
    improvement_note: str = ""
    status: Literal["open", "reviewed"] = "open"
    linked_entry_id: str | None = None


class RealQuestionUpdate(RealQuestionCreate):
    question_text: NonBlank = Field(default="")


class RealInterviewUpdate(Model):
    company: NonBlank = Field(default="")
    role: str = ""
    round_name: RoundName = "一面"
    interview_date: date = Field(default_factory=date.today)
    status: InterviewStatus = "in_progress"
    focus_branch: str = ""
    summary_notes: str = ""
    linked_entry_ids: list[str] = Field(default_factory=list)


class RealInterviewCreate(RealInterviewUpdate):
    company: NonBlank
    questions: list[RealQuestionCreate] = Field(default_factory=list)
