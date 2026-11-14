"""Scoping conversation: a few clickable questions before a map is built.

The model only proposes wording and candidates; every number shown with an
option (`evidence`) is counted from OpenAlex or from the sampled papers.
State lives on the project document under `conversation`:
  topic, sample[{id,title,abstract,year,type}], questions[Question], answers{id: Answer},
  skipped[ids that did not apply], summary, cache (work that survives a changed answer).
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import date
from typing import Any

from backend.llm.prompts import system
from backend.pipeline.base import tokens, value_kind
from backend.pipeline.detect import MIN_DIM_FILL
from backend.pipeline.extract import extract_papers
from backend.pipeline.scope import normalise, propose_dimensions, slug
from backend.store.models import Answer, Question, QuestionOption, ScopeSummary, YearsChart, dump

log = logging.getLogger(__name__)

ORDER = ["scope", "goal", "window", "dims", "exclude"]
SAMPLE_EACH = 30
SAMPLE_YEARS = 15
FILL_SAMPLE = 20
EXCLUDE_SAMPLE = 30
WINDOW_YEARS = [3, 5, 8, 12]
ENOUGH_PAPERS = 300
THIN_MAP = 150
MAX_CUSTOM_DIMS = 3
GOALS = [
    ("thesis", "Thesis topic", "Favours narrow gaps you can close in a year with public data."),
    ("grant", "Grant proposal", "Favours gaps with large, growing neighbourhoods."),
    ("related-work", "Related-work section", "Favours coverage: every dense area and who works there."),
]
TYPE_KINDS = [
    ("reviews", "Review articles", {"review"}),
    ("editorials", "Editorials and letters", {"editorial", "letter"}),
    ("preprints", "Preprints, not yet peer reviewed", {"preprint"}),
]
_STOP = {"the", "and", "for", "of", "in", "on", "a", "an", "to", "with", "from", "by", "using", "based"}

SUBFIELDS_SCHEMA = {
    "type": "object",
    "properties": {
        "narrower": {"type": "array", "items": {"type": "object", "properties": {"label": {"type": "string"}, "description": {"type": "string"}, "terms": {"type": "string"}}, "required": ["label", "description", "terms"]}},
        "broader": {"type": "object", "properties": {"label": {"type": "string"}, "description": {"type": "string"}}, "required": ["label", "description"]},
    },
    "required": ["narrower", "broader"],
}
SUBFIELDS_BODY = """
A researcher names a topic. Using the titles of papers found on it, propose 2 to 4 narrower subfields
of the topic and one broader framing that contains it. Each is a short search phrase (three to eight words,
plain English, no quotation marks) a literature search would match, with a one-line description of what
it covers. For each narrower subfield also give `terms`: one to three words that set it apart within the
topic and would appear in such a paper's title or abstract (e.g. "gills", "human health risk"). Do not
repeat the topic itself. Do not give numbers.
"""
CUSTOM_DIM_SCHEMA = {"type": "object", "properties": {"values": {"type": "array", "items": {"type": "string"}}}, "required": ["values"]}
CUSTOM_DIM_BODY = """
A researcher wants papers on the topic placed along a dimension they name. Propose 3 to 6 mutually
exclusive values (one to four words each, plain English) that papers on the topic would take on that
dimension, covering most of them. Give no numbers.
"""
EXCLUSIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "kinds": {"type": "array", "items": {"type": "string"}},
        "papers": {
            "type": "array",
            "items": {"type": "object", "properties": {"n": {"type": "integer"}, "kinds": {"type": "array", "items": {"type": "string"}}}, "required": ["n", "kinds"]},
        },
    },
    "required": ["kinds", "papers"],
}
EXCLUSIONS_BODY = """
A researcher is mapping a topic and may want to leave out some kinds of papers (for example
simulation-only studies, position papers, or studies of one narrow application). Looking at the numbered papers,
name 2 or 3 such kinds that are specific to this topic, as short plain labels. Then, for every paper
that is of one of those kinds, return its number n and the labels it fits, using the labels exactly as in "kinds".
Judge each paper only from its title and abstract.
"""


class AnswerError(ValueError):
    """The answer does not fit its question; the message is shown to the user."""


# ── Small helpers ────────────────────────────────────────────────────────────


def this_year() -> int:
    return date.today().year


def papers_text(n: int) -> str:
    return f"{n:,} paper" + ("" if n == 1 else "s")


def count_evidence(n: int) -> str:
    return f"≈ {papers_text(n)}"


def sample_info(sample: list[dict[str, Any]]) -> dict[str, Any]:
    years: dict[str, int] = {}
    for p in sample:
        if p.get("year"):
            years[str(p["year"])] = years.get(str(p["year"]), 0) + 1
    return {"size": len(sample), "years": dict(sorted(years.items()))}


async def take_sample(openalex, topic: str) -> list[dict[str, Any]]:
    """One keyword and one meaning-based search over the recent years; papers with abstracts only."""
    years = (this_year() - SAMPLE_YEARS, this_year())
    found = await asyncio.gather(
        openalex.search(topic, mode="keyword", years=years, per_page=SAMPLE_EACH),
        openalex.search(topic, mode="semantic", years=years, per_page=SAMPLE_EACH),
    )
    seen: dict[str, dict[str, Any]] = {}
    for p in [p for batch in found for p in batch]:
        if p["id"] not in seen and (p.get("abstract") or "").strip():
            seen[p["id"]] = {k: p.get(k) for k in ("id", "title", "abstract", "year", "type")}
    return list(seen.values())


def _relevant(sample: list[dict[str, Any]], topic: str, k: int) -> list[dict[str, Any]]:
    """The sampled papers that share the most words with the topic (stable for ties)."""
    want = tokens(topic) - _STOP
    scored = [(len(want & tokens(f"{p['title']} {p['abstract']}")), i) for i, p in enumerate(sample)]
    hits = [i for s, i in sorted(scored, key=lambda t: (-t[0], t[1])) if s > 0]
    return [sample[i] for i in (hits or range(len(sample)))[:k]]


def _clean(text: Any, limit: int = 120) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().strip("\"“”")[:limit].strip()


def _split_names(text: str | None) -> list[str]:
    seen: list[str] = []
    for part in re.split(r"[,;\n]", text or ""):
        part = _clean(part, 80)
        if part and part.lower() not in {s.lower() for s in seen}:
            seen.append(part)
    return seen


def parse_years(text: str) -> tuple[int, int] | None:
    nums = [int(x) for x in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text)]
    if len(nums) >= 2:
        return nums[0], nums[1]
    if len(nums) == 1:
        return nums[0], this_year()
    return None


def _window_from_id(option_id: str) -> tuple[int, int]:
    n = int(option_id.removeprefix("last-"))
    return this_year() - n + 1, this_year()


# ── Reading the answers so far ───────────────────────────────────────────────


def _answer(state: dict[str, Any], qid: str) -> dict[str, Any] | None:
    return state["answers"].get(qid)


def _question(state: dict[str, Any], qid: str) -> dict[str, Any] | None:
    return next((q for q in state["questions"] if q["id"] == qid), None)


def _option_label(state: dict[str, Any], qid: str, option_id: str) -> str | None:
    q = _question(state, qid)
    return next((o["label"] for o in (q or {}).get("options", []) if o["id"] == option_id), None)


def refined_topic(state: dict[str, Any]) -> str:
    a = _answer(state, "scope")
    if not a:
        return state["topic"]
    if _clean(a.get("other"), 300):
        return _clean(a["other"], 300)
    if a.get("selected"):
        if a["selected"][0] == "keep":  # its label is button text ("Keep my topic as it is"), not a topic
            return state["topic"]
        return _option_label(state, "scope", a["selected"][0]) or state["topic"]
    return state["topic"]


def chosen_goal(state: dict[str, Any]) -> str:
    a = _answer(state, "goal")
    return a["selected"][0] if a and a.get("selected") else "thesis"


def chosen_window(state: dict[str, Any]) -> tuple[int, int]:
    a = _answer(state, "window")
    if a:
        if _clean(a.get("other")):
            parsed = parse_years(a["other"])
            if parsed:
                return parsed
        if a.get("selected"):
            return _window_from_id(a["selected"][0])
    return this_year() - 7, this_year()


# ── Questions ────────────────────────────────────────────────────────────────


def scope_query(state: dict[str, Any]) -> list[str]:
    """Phrases (ANDed) that count papers for the chosen scope: a narrower subfield is the
    topic plus its distinguishing terms, so its count is always a subset of the topic's."""
    a = _answer(state, "scope")
    queries = state.get("scopeQueries") or {}
    if a and _clean(a.get("other"), 300):
        return [_clean(a["other"], 300)]
    if a and a.get("selected") and a["selected"][0] in queries:
        return list(queries[a["selected"][0]])
    return [refined_topic(state)]


async def _counts(openalex, queries: list[str | list[str]]) -> list[int | None]:
    out = await asyncio.gather(*(openalex.count(q) for q in queries), return_exceptions=True)
    return [None if isinstance(x, BaseException) else x for x in out]


async def scope_question(llm, openalex, state: dict[str, Any]) -> Question | None:
    topic = state["topic"]
    if not state["sample"]:
        return None
    titles = "\n".join(f"- {_clean(p['title'], 160)}" for p in state["sample"][:40])
    proposals: list[tuple[str, str, str]] = []
    specs: dict[str, list[str]] = {"keep": [topic]}
    try:
        out = await llm.json(
            task="conversation.subfields",
            system=system("conversation.subfields", SUBFIELDS_BODY),
            prompt=f"Topic: {topic}\n\nTitles of papers found on it:\n{titles}",
            schema=SUBFIELDS_SCHEMA,
        )
        used = {topic.lower()}
        for n, item in enumerate(out.get("narrower") or [], 1):
            label = _clean(item.get("label"))
            if label and label.lower() not in used and n <= 4:
                used.add(label.lower())
                oid = f"narrow-{len(proposals) + 1}"
                terms = _clean(item.get("terms"), 60)
                specs[oid] = [topic, terms] if terms else [label]
                proposals.append((oid, label, _clean(item.get("description"), 200)))
        broad = out.get("broader") or {}
        label = _clean(broad.get("label"))
        if label and label.lower() not in used:
            specs["broad"] = [label]
            proposals.append(("broad", label, _clean(broad.get("description"), 200)))
    except Exception:
        log.exception("subfield proposal failed for %r", topic)
    state["scopeQueries"] = specs
    counts = await _counts(openalex, [specs["keep"]] + [specs[oid] for oid, _, _ in proposals])

    def evidence(n: int | None) -> str | None:
        return count_evidence(n) if n is not None else None

    options = [QuestionOption(id="keep", label="Keep my topic as it is", detail=topic, evidence=evidence(counts[0]))]
    for (oid, label, detail), n in zip(proposals, counts[1:]):
        detail = (("Broader: " if oid == "broad" else "") + detail) or None
        options.append(QuestionOption(id=oid, label=label, detail=detail, evidence=evidence(n)))
    return Question(
        id="scope",
        kind="single",
        prompt="How wide should the map be?",
        why="A narrower topic gives a denser map; a broader one shows more of the neighbouring work. Counts are papers on OpenAlex whose title or abstract mentions each topic.",
        options=options,
        allow_other=True,
        preselected=["keep"],
    )


def goal_question() -> Question:
    return Question(
        id="goal",
        kind="single",
        prompt="What is the map for?",
        why="The purpose decides which gaps are ranked first.",
        options=[QuestionOption(id=i, label=label, detail=hint) for i, label, hint in GOALS],
        allow_other=False,
        preselected=["thesis"],
    )


async def window_question(openalex, state: dict[str, Any]) -> Question:
    topic = refined_topic(state)
    last = this_year()
    counts: dict[str, int] | None = None
    try:
        raw = await openalex.year_counts(scope_query(state), years=(last - SAMPLE_YEARS + 1, last))
        counts = {str(y): int(raw.get(str(y), 0)) for y in range(last - SAMPLE_YEARS + 1, last + 1)}
    except Exception:
        log.exception("year counts failed for %r", topic)
    options, totals = [], {}
    for n in WINDOW_YEARS:
        y0, y1 = _window_from_id(f"last-{n}")
        total = sum(counts[str(y)] for y in range(y0, y1 + 1)) if counts else None
        totals[f"last-{n}"] = total
        options.append(QuestionOption(id=f"last-{n}", label=f"Last {n} years", detail=f"{y0}–{y1}", evidence=count_evidence(total) if total is not None else None))
    enough = [oid for oid, t in totals.items() if t is not None and t >= ENOUGH_PAPERS]
    pick = enough[0] if enough else ("last-8" if counts is None else options[-1].id)
    return Question(
        id="window",
        kind="single",
        prompt="Which years should it cover?",
        why="A shorter window follows the current frontier; a longer one finds older work that may already have covered a gap.",
        options=options,
        allow_other=True,
        preselected=[pick],
        chart=YearsChart(counts=counts) if counts is not None else None,
    )


def _fill(results: list[dict[str, Any]], dims: list[dict[str, Any]]) -> dict[str, int]:
    return {d["id"]: sum(1 for r in results if d["id"] in (r.get("facets") or {})) for d in dims}


async def dims_question(llm, state: dict[str, Any]) -> Question | None:
    topic, goal, window = refined_topic(state), chosen_goal(state), chosen_window(state)
    key = [topic, goal, list(window)]
    cache = state["cache"].get("dims")
    if not cache or cache["key"] != key:
        cache = {"key": key, "dims": [], "counts": {}, "n": 0, "failed": False}
        try:
            dims = await propose_dimensions(llm, topic, goal, window)
            sample = [p for p in _relevant(state["sample"], topic, FILL_SAMPLE)]
            results = await extract_papers(llm, dims, sample, topic)
            cache.update(dims=dims, counts=_fill(results, dims), n=len(sample))
        except Exception:
            log.exception("dimension candidates failed for %r", topic)
            cache["failed"] = True
        state["cache"]["dims"] = cache
    if not cache["dims"] or not cache["n"]:
        return None
    n = cache["n"]
    ranked = sorted(cache["dims"], key=lambda d: -cache["counts"][d["id"]])
    well = [d["id"] for d in cache["dims"] if cache["counts"][d["id"]] / n >= MIN_DIM_FILL]
    pre = well if len(well) >= 2 else [d["id"] for d in ranked[:2]]
    return Question(
        id="dims",
        kind="multi",
        prompt="Which dimensions should the map use?",
        why="Each paper is placed on these by what its abstract states; gaps are combinations nobody has studied.",
        options=[
            QuestionOption(
                id=d["id"],
                label=d["name"],
                detail=" · ".join(v["label"] for v in d["values"]),
                evidence=f"stated in {cache['counts'][d['id']]} of {n} abstracts",
            )
            for d in cache["dims"]
        ],
        allow_other=True,
        preselected=pre,
    )


async def exclude_question(llm, state: dict[str, Any]) -> Question | None:
    topic = refined_topic(state)
    papers = _relevant(state["sample"], topic, EXCLUDE_SAMPLE)
    if not papers:
        return None
    n = len(papers)
    options: list[QuestionOption] = []
    for oid, label, kinds in TYPE_KINDS:
        k = sum(1 for p in papers if p.get("type") in kinds)
        if k:
            options.append(QuestionOption(id=oid, label=label, evidence=f"{k} of {n} sampled papers"))
    try:
        body = "\n\n".join(f"[{i}] {_clean(p['title'], 200)}\n{_clean(p['abstract'], 300)}" for i, p in enumerate(papers, 1))
        out = await llm.json(
            task="conversation.exclusions",
            system=system("conversation.exclusions", EXCLUSIONS_BODY),
            prompt=f"Topic: {topic}\n\nPapers:\n\n{body}",
            schema=EXCLUSIONS_SCHEMA,
        )
        kinds = []
        for raw in out.get("kinds") or []:
            label = _clean(raw, 60)
            label = label[:1].upper() + label[1:] if label else label
            if label and label.lower() not in {k.lower() for k in kinds} | {o.label.lower() for o in options}:
                kinds.append(label)
        for label in kinds[:3]:
            flagged = {
                e["n"]
                for e in out.get("papers") or []
                if isinstance(e.get("n"), int) and 1 <= e["n"] <= n and label.lower() in {_clean(k, 60).lower() for k in e.get("kinds") or []}
            }
            if flagged:
                options.append(QuestionOption(id=f"kind-{len([o for o in options if o.id.startswith('kind-')]) + 1}", label=label, evidence=f"{len(flagged)} of {n} sampled papers"))
    except Exception:
        log.exception("exclusion candidates failed for %r", topic)
    if not options:
        return None
    return Question(
        id="exclude",
        kind="multi",
        prompt="Should any kinds of papers be left out?",
        why="Papers of the kinds you tick are not counted when the map is built. Skip this if you want everything.",
        options=options,
        allow_other=True,
        allow_skip=True,
    )


async def build_question(qid: str, llm, openalex, state: dict[str, Any]) -> Question | None:
    if qid == "scope":
        return await scope_question(llm, openalex, state)
    if qid == "goal":
        return goal_question()
    if qid == "window":
        return await window_question(openalex, state)
    if qid == "dims":
        return await dims_question(llm, state)
    return await exclude_question(llm, state)


# ── Answers ──────────────────────────────────────────────────────────────────


def check_answer(question: dict[str, Any], answer: Answer) -> dict[str, Any]:
    """The answer as stored, or AnswerError."""
    ids = {o["id"] for o in question["options"]}
    if answer.skipped:
        if not question.get("allowSkip"):
            raise AnswerError("This question cannot be skipped.")
        return dump(Answer(skipped=True))
    unknown = [s for s in answer.selected if s not in ids]
    if unknown:
        raise AnswerError("That choice is not one of the options for this question.")
    if len(set(answer.selected)) != len(answer.selected):
        raise AnswerError("Each option can be chosen only once.")
    other = _clean(answer.other, 300) or None
    if other and not question.get("allowOther"):
        raise AnswerError("This question does not take a written answer.")
    if question["kind"] == "single":
        if len(answer.selected) > 1:
            raise AnswerError("Choose one option.")
        if not answer.selected and not other:
            raise AnswerError("Choose an option or write your own.")
    if question["id"] == "window" and other and parse_years(other) is None:
        raise AnswerError("Write the years like 2015-2020.")
    if question["id"] == "window" and other:
        y0, y1 = parse_years(other)  # type: ignore[misc]
        if not (1950 <= y0 <= y1 <= this_year() + 1):
            raise AnswerError(f"The years must run from 1950 or later, end no later than {this_year() + 1}, and start first.")
    return dump(Answer(selected=answer.selected, other=other))


def record_answer(state: dict[str, Any], question_id: str, answer: Answer) -> None:
    """Store an answer; answering an earlier question again discards everything after it."""
    ids = [q["id"] for q in state["questions"]]
    if question_id not in ids:
        raise AnswerError("That question has not been asked yet.")
    stored = check_answer(_question(state, question_id), answer)
    later = {q for q in ORDER[ORDER.index(question_id) + 1 :]}
    state["questions"] = [q for q in state["questions"] if q["id"] not in later]
    state["answers"] = {k: v for k, v in state["answers"].items() if k not in later}
    state["skipped"] = [s for s in state["skipped"] if s not in later]
    state["answers"][question_id] = stored
    state["summary"] = None


async def advance(llm, openalex, state: dict[str, Any]) -> None:
    """Ask the next question that applies, or build the summary when none is left."""
    for qid in ORDER:
        if _question(state, qid) and qid not in state["answers"]:
            return
        if qid in state["answers"] or qid in state["skipped"]:
            continue
        question = await build_question(qid, llm, openalex, state)
        if question is None:
            state["skipped"].append(qid)
            continue
        state["questions"].append(dump(question))
        return
    state["summary"] = await build_summary(llm, openalex, state)


def next_id(state: dict[str, Any]) -> str | None:
    return next((q["id"] for q in state["questions"] if q["id"] not in state["answers"]), None)


# ── Summary ──────────────────────────────────────────────────────────────────


async def _custom_dims(llm, state: dict[str, Any], names: list[str], topic: str) -> list[tuple[dict[str, Any], float]]:
    """Dimensions the user typed: the model proposes values, the sample measures how often they are stated."""
    titles = "\n".join(f"- {_clean(p['title'], 160)}" for p in state["sample"][:20])
    sample = _relevant(state["sample"], topic, FILL_SAMPLE)
    out: list[tuple[dict[str, Any], float]] = []
    store = state["cache"].setdefault("custom", {})
    for name in names[:MAX_CUSTOM_DIMS]:
        key = f"{topic}|{name.lower()}"
        if key not in store:
            store[key] = None
            try:
                res = await llm.json(
                    task="conversation.custom_dim",
                    system=system("conversation.custom_dim", CUSTOM_DIM_BODY),
                    prompt=f"Topic: {topic}\nDimension: {name}\n\nTitles of papers found on the topic:\n{titles}",
                    schema=CUSTOM_DIM_SCHEMA,
                )
                dims = normalise([{"name": name, "values": res.get("values") or []}])
                if dims and sample:
                    read = await extract_papers(llm, dims, sample, topic)
                    store[key] = {"dim": dims[0], "fill": _fill(read, dims)[dims[0]["id"]] / len(sample)}
            except Exception:
                log.exception("custom dimension %r failed", name)
        if store[key]:
            out.append((store[key]["dim"], store[key]["fill"]))
    return out


async def build_summary(llm, openalex, state: dict[str, Any]) -> dict[str, Any]:
    topic, goal, window = refined_topic(state), chosen_goal(state), chosen_window(state)
    notes: list[str] = []
    dims: list[dict[str, Any]] = []
    fill: dict[str, float] = {}
    used: set[str] = set()

    def add(dim: dict[str, Any], share: float) -> None:
        base, n = dim["id"], 2
        ident = base
        while ident in used:
            suffix = f"-{n}"
            ident, n = base[: 24 - len(suffix)].rstrip("-") + suffix, n + 1
        used.add(ident)
        dims.append({**dim, "id": ident})
        fill[ident] = round(share, 3)

    cache = state["cache"].get("dims")
    answer = _answer(state, "dims")
    if cache and cache.get("n") and answer:
        by_id = {d["id"]: d for d in cache["dims"]}
        for did in answer.get("selected") or []:
            if did in by_id:
                add(by_id[did], cache["counts"][did] / cache["n"])
        typed = _split_names(answer.get("other"))
        if typed:
            custom = await _custom_dims(llm, state, typed, topic)
            for dim, share in custom:
                add({**dim, "id": slug(dim["name"])}, share)
            if len(custom) < len(typed[:MAX_CUSTOM_DIMS]):
                notes.append("Values could not be proposed for every dimension you typed; add them by hand before building.")
    elif cache and cache.get("failed") or not cache:
        notes.append("Dimensions could not be proposed just now; you can add your own before building the map.")
    elif cache and not cache.get("n"):
        notes.append("No sampled abstracts matched the topic closely enough to suggest dimensions; add your own before building the map.")

    try:
        estimated = await openalex.count(scope_query(state), years=window)
    except Exception:
        log.exception("paper count failed for %r", topic)
        estimated = None
    if estimated is not None and estimated < THIN_MAP:
        notes.append(f"About {estimated:,} papers match: the map will be thin." if estimated else "No papers match in these years: widen the topic or the years.")
    for d in dims:
        for v in d["values"]:
            if value_kind(v) != "choice":
                what = "describes something missing" if value_kind(v) == "absence" else "groups several cases"
                notes.append(
                    f"“{v['label']}” {what}, so it is shown on the map but not used to look for unstudied combinations."
                )
    sparse = [d for d in dims if fill[d["id"]] < MIN_DIM_FILL]
    for d in sparse:
        notes.append(f"“{d['name']}” is stated in only {round(fill[d['id']] * 100)}% of abstracts; it will not be used to look for gaps.")
    if len(dims) - len(sparse) < 2 and dims:
        notes.append("At least two dimensions need to be stated often enough to find gaps; choose more or add your own.")
    elif not dims and not any("add your own" in n for n in notes):
        notes.append("No dimensions are chosen yet; add at least two before building the map.")

    exclude: list[str] = []
    ex = _answer(state, "exclude")
    if ex and not ex.get("skipped"):
        exclude = [_option_label(state, "exclude", s) or s for s in ex.get("selected") or []]
        exclude += [x for x in _split_names(ex.get("other")) if x.lower() not in {e.lower() for e in exclude}]
    return dump(
        ScopeSummary(
            topic=topic,
            goal=goal,  # type: ignore[arg-type]
            window=window,
            dims=dims,  # type: ignore[arg-type]
            exclude=exclude,
            estimated_papers=estimated or 0,
            dim_fill=fill,
            notes=notes,
        )
    )
