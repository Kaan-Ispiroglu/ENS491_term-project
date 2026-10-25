# ResearchLens

ENS491 term project. ResearchLens maps a research field (papers placed on user-confirmed dimensions), finds gaps as unstudied combinations and other patterns, checks each gap against the literature for prior work, and reports how likely it is still open (P(open)) with cited, span-verified evidence.

Start every session by reading `docs/HANDOFF.md` (current state, decisions, next tasks) and `docs/PLAN.md` (scope, architecture, schedule).

## Layout

- `web/`: React + TypeScript + Vite UI. Complete, running on demo data from `web/src/data/`. Types in `web/src/data/types.ts` are the API contract.
- Top-level `*.py`: the legacy FastAPI backend. Being restructured into `backend/` (see PLAN.md §2). `main.py`, `graph_store.py`, `query.py` are broken leftovers.
- `docs/`: plan and handoff. The design doc and feasibility report live in Claude Docs (links in HANDOFF.md).

## Commands

```sh
cd web && npm install && npm run dev     # UI on http://localhost:5173 (proxies /api to :8000)
cd web && npm run build                  # type-check + production build
cd web && npm run e2e                    # end-to-end smoke test (dev server must be running)
pip install -r requirements.txt && uvicorn server:app --reload --port 8000   # legacy backend
```

## Conventions

- UI copy is plain academic English: "likely still open", "checking prior work", "gap report". Never surface internal names (Tribunal, dossier, P(open), capture–recapture, detector score) in the interface.
- Gaps are never decided by an LLM's opinion. A verdict comes from structured matching of extracted facets; the LLM only explains it.
- Every quote shown to users must be an exact substring of the source text. Every claim cites a paper or a map count.
- Keep the web demo mode working (it is the fallback for demos and UI work) until the real API fully replaces it.
- Secrets live in `.env` (see `.env.example`); never commit them.
