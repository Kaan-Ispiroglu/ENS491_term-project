# ResearchLens backend

FastAPI app that builds a field map from real papers, finds gaps, checks them against prior work and serves the web UI's API (`web/src/data/types.ts` is the contract).

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/uvicorn backend.app:app --reload --port 8000
.venv/bin/pytest backend/tests -q
```

## Layout

| Path | What it holds |
| --- | --- |
| `app.py` | App factory, CORS, startup (resume builds, snapshot loop, nightly watch job) |
| `config.py` | `get_settings()`: everything read from `.env` |
| `api/` | Routers: `health.py`, `projects.py`, `gaps.py`, `assistant.py`, `auth.py` (JWT via JWKS, dev user without it) |
| `pipeline/` | One module per build stage, each with `async def run(ctx: StageContext)`; `base.py` has the context and helpers |
| `jobs/runner.py` | Runs stages in order, records job state and events in MongoDB, resumes unfinished builds |
| `jobs/scheduler.py` | Nightly re-check of watched gaps |
| `llm/router.py` | `LLMRouter.json(task=, system=, prompt=, schema=)`: providers with fallback, JSON-schema output, response cache |
| `llm/prompts/` | `system(task, body)`: every system prompt starts with `TASK: <name>` |
| `sources/openalex.py` | Keyword search (channel A), semantic search (channel B), lookups, forward citations, response cache |
| `store/` | `mongo.py` (Atlas or in-memory with a JSON snapshot), `models.py` (API models), `views.py` (DB → API JSON) |
| `tests/` | Offline tests: `fakes.py` (FakeProvider, FakeOpenAlex), `fake_handlers/<stage>.py`, `fixtures/` (recorded OpenAlex corpus) |

## Build stages

`harvest → screen → extract → coverage → detect → tribunal → confidence → report` (`jobs/runner.py: STAGES`). Each stage reads and writes MongoDB (field lists in `store/mongo.py: COLLECTIONS`) and must be idempotent: a resumed build reruns an unfinished stage from the start.

Progress goes through `ctx`: `await ctx.log(text)` (plain sentences, shown on the build screen), `await ctx.count(found=, mapped=, gaps=, checked=)`, `await ctx.snapshot()` (year histogram + cell counts). Events are stored in `build_events` and streamed by `GET /api/projects/{id}/build/events` (SSE).

## Rules every module follows

- **Verdicts are structured, not opinions.** A gap closes only if a found paper's extracted facets cover its cell. The LLM may explain a verdict; it never decides one.
- **Quotes are exact.** Every quote stored or shown is an exact substring of the source text with its character span (`pipeline/base.py: find_span`). Anything that does not match is dropped.
- **Everything cites.** Report sentences cite a paper or a map count; uncited sentences are dropped.
- **Plain wording in anything user-facing** (log lines, errors, report text): "likely still open", "checking prior work". Never internal names (Tribunal, dossier, P(open), capture–recapture, detector score).
- **LLM calls:** always through `ctx.llm.json(...)` with a JSON schema and a `TASK:` system prompt; batch where the plan says so; no fence stripping in callers.
- **No network in tests.** Use the fakes; add a handler in `tests/fake_handlers/<stage>.py` for each new task prefix.
- **Backtests:** every search passes `until=ctx.until` so results stop at the cutoff date.
