# ResearchLens

ENS491 term project. ResearchLens maps a research field (papers placed on user-confirmed dimensions), finds gaps as unstudied combinations and other patterns, checks each gap against the literature for prior work, and reports how likely it is still open (P(open)) with cited, span-verified evidence.

Start every session by reading `docs/HANDOFF.md` (current state, decisions, next tasks) and `docs/PLAN.md` (scope, architecture, schedule).

## Layout

- `web/`: React + TypeScript + Vite UI. Talks to the real API by default; `VITE_DEMO=1` runs it on the demo data in `web/src/data/`. Types in `web/src/data/types.ts` are the API contract.
- `backend/`: FastAPI app and the build pipeline (see `backend/README.md`). The API is specified in `docs/API.md`.
- `eval/`: evaluation chapter tooling: gold-set annotation, metrics, backtest, baselines (see `eval/README.md`).
- `deploy/`, `Dockerfile`, `docker-compose.yml`: VPS deploy with Caddy (see `deploy/README.md`).
- `docs/`: plan, handoff, API, what is needed from the team, and checks still to run by hand. The design doc and feasibility report live in Claude Docs (links in HANDOFF.md).

## Commands

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/uvicorn backend.app:app --reload --port 8000   # API on :8000 (reads .env)
.venv/bin/pytest -q                                      # offline backend + eval tests
cd web && npm install && npm run dev     # UI on http://localhost:5173 (proxies /api to :8000)
cd web && npm run dev:demo               # UI on demo data, no backend needed
cd web && npm run build                  # type-check + production build
cd web && npm run e2e                    # end-to-end smoke test (needs `npm run dev:demo` running)
```

## Conventions

- UI copy is plain academic English: "likely still open", "checking prior work", "gap report". Never surface internal names (Tribunal, dossier, P(open), capture–recapture, detector score) in the interface.
- Gaps are never decided by an LLM's opinion. A verdict comes from structured matching of extracted facets; the LLM only explains it.
- Every quote shown to users must be an exact substring of the source text. Every claim cites a paper or a map count.
- Keep the web demo mode working (`VITE_DEMO=1`); it is the fallback for demos and UI work.
- Tests never touch the network: LLM and OpenAlex are faked (`backend/tests/fakes.py`, `fake_handlers/`). Every LLM task `<stage>.<what>` needs a fake handler.
- Secrets live in `.env` (see `.env.example`); never commit them.
