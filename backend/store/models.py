"""API models. They mirror web/src/data/types.ts field for field.

Serialise with `dump(model)` so the JSON uses the web's camelCase names and
leaves out optional fields that are unset (TypeScript `field?:`).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

DimId = str
ValueId = str
GapKind = Literal["empty-cell", "bridge", "contradiction", "persistent"]
Verdict = Literal["open", "partial", "closed", "unverified"]
Goal = Literal["thesis", "grant", "related-work"]
ProjectStatus = Literal["scoping", "building", "ready"]
WatchKind = Literal["closed", "strengthened", "weakened", "new-evidence"]


class Model(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True, extra="ignore")


def dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(by_alias=True, exclude_none=True, mode="json")


class DimValue(Model):
    id: ValueId
    label: str
    # "choice" (default) can become a gap; "catchall" groups several/other cases; "absence" is something missing.
    kind: Literal["choice", "catchall", "absence"] | None = None


class Dimension(Model):
    id: DimId
    name: str
    values: list[DimValue]


class Paper(Model):
    id: str
    title: str
    authors: str
    year: int
    venue: str
    citations: int
    open_access: bool
    facets: dict[DimId, ValueId]
    # Further values of a dimension the paper also states (the main one is in `facets`).
    also_facets: dict[DimId, list[ValueId]] | None = None
    # No abstract was available: the paper is placed from its title alone.
    title_only: bool | None = None


class Quote(Model):
    text: str
    paper: str
    authors: str
    year: int
    section: str
    span: tuple[int, int]


class PriorWork(Model):
    paper: str
    authors: str
    year: int
    why: str


class Confidence(Model):
    prior: float
    coverage: float
    extraction: float
    papers_checked: int
    # False while `extraction` is the default rather than a measured value.
    extraction_measured: bool | None = None
    # Set only when the likelihood rests on measured parameters (model "v2"); see pipeline/confidence.py.
    model: Literal["v2"] | None = None
    expected: float | None = None
    pi0: float | None = None
    s: float | None = None
    lambda_: float | None = Field(default=None, alias="lambda")
    f: float | None = None
    closing_papers: int | None = None
    calibrated_on: int | None = None
    verdict: Verdict | None = None
    p: float | None = None
    measured: bool | None = None


class StudySketch(Model):
    data: str
    method: str
    baseline: str
    metric: str


class Gap(Model):
    id: str
    kind: GapKind
    title: str
    claim: str
    cell: dict[DimId, ValueId] | None = None
    verdict: Verdict
    confidence: Confidence | None = None
    p_open_override: float | None = None
    # Papers the combination would hold by chance (unstudied-combination gaps only).
    expected: float | None = None
    detector_score: float
    feasibility: float
    grounds: list[str]
    warrant: str
    quotes: list[Quote]
    rebuttal: PriorWork | None = None
    closed_by: PriorWork | None = None
    # Papers that passed the two-sided check and close the gap (verdict "closed" only).
    closing_papers: int | None = None
    question: str
    study: StudySketch
    detected_on: str
    # Flagged by the plausibility check; kept, never checked against prior work, restorable by the user.
    set_aside: Literal["implausible"] | None = None


class WatchEvent(Model):
    gap_id: str
    date: str
    kind: WatchKind
    text: str


class Project(Model):
    id: str
    topic: str
    goal: Goal
    window: tuple[int, int]
    status: ProjectStatus
    dims: list[Dimension]
    papers: list[Paper]
    gaps: list[Gap]
    implausible: list[dict[DimId, ValueId]]
    created_on: str
    built_on: str | None = None
    coverage: float
    # False when the search coverage could not be estimated (`coverage` is then a low working value).
    coverage_estimated: bool | None = None
    since_last_visit: list[str]
    events: list[WatchEvent]
    seed: int
    demo: bool


class ProjectSummary(Model):
    """List view: a project without its papers and gaps, plus counts."""

    id: str
    topic: str
    goal: Goal
    window: tuple[int, int]
    status: ProjectStatus
    dims: list[Dimension]
    created_on: str
    built_on: str | None = None
    coverage: float
    coverage_estimated: bool | None = None
    paper_count: int
    gap_count: int
    open_gap_count: int
    since_last_visit: list[str]
    demo: bool


# ── Request bodies ───────────────────────────────────────────────────────────


class CreateProject(Model):
    topic: str = Field(min_length=3, max_length=300)
    goal: Goal = "thesis"
    window: tuple[int, int]


class ScopeUpdate(Model):
    dims: list[Dimension] = Field(min_length=2, max_length=6)


class DismissBody(Model):
    reason: str = Field(default="", max_length=500)


class ChallengeBody(Model):
    doi: str = Field(min_length=3, max_length=300)


class AssistantMessage(Model):
    role: Literal["user", "assistant"]
    text: str


class AssistantRequest(Model):
    question: str = Field(min_length=1, max_length=2000)
    project_id: str | None = None
    gap_id: str | None = None
    # A paper of the map to read (its OpenAlex id); used only when PAPER_READING=1.
    paper_id: str | None = Field(default=None, max_length=200)
    history: list[AssistantMessage] = []


# Clickable questions (web/src/data/conversation.ts).


class QuestionOption(Model):
    id: str
    label: str
    detail: str | None = None
    # Counted from real papers, never estimated by a model.
    evidence: str | None = None


class YearsChart(Model):
    kind: Literal["years"] = "years"
    counts: dict[str, int]


class Question(Model):
    id: str
    kind: Literal["single", "multi"]
    prompt: str
    why: str | None = None
    options: list[QuestionOption]
    allow_other: bool = False
    allow_skip: bool = False
    preselected: list[str] | None = None
    chart: YearsChart | None = None


class Answer(Model):
    selected: list[str] = []
    other: str | None = Field(default=None, max_length=300)
    skipped: bool = False


class ScopeSummary(Model):
    topic: str
    goal: Goal
    window: tuple[int, int]
    dims: list[Dimension]
    exclude: list[str]
    estimated_papers: int
    dim_fill: dict[str, float]
    notes: list[str]


class SampleInfo(Model):
    size: int
    years: dict[str, int]


class Conversation(Model):
    project_id: str
    questions: list[Question]
    answers: dict[str, Answer]
    next: str | None
    summary: ScopeSummary | None = None
    sample: SampleInfo


class StartConversation(Model):
    topic: str = Field(min_length=3, max_length=300)


class AnswerBody(Model):
    question_id: str
    answer: Answer


class SplitSuggestBody(Model):
    dim_id: str
    value_id: str


class SplitBody(Model):
    dim_id: str
    value_id: str
    into: list[str] = Field(min_length=2, max_length=6)


# Reply shape from web/src/data/assistant.ts.


class Source(Model):
    label: str
    to: str | None = None


class Link(Model):
    label: str
    to: str


class MapCommand(Model):
    type: Literal["axes", "filter"]
    x: str | None = None
    y: str | None = None
    kind: Literal["all", "empty-cell", "bridge", "contradiction", "persistent"] | None = None


class ReplyAction(Model):
    type: Literal["command", "open", "watch", "export"]
    label: str
    command: MapCommand | None = None
    to: str | None = None
    gap_id: str | None = None
    format: Literal["bib", "md"] | None = None


class Reply(Model):
    text: str
    sources: list[Source]
    links: list[Link]
    command: MapCommand | None = None
    applied: str | None = None
    suggestions: list[str] | None = None
    ask: Question | None = None
    actions: list[ReplyAction] | None = None
