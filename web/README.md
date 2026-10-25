# ResearchLens web

The new interface for the Gap Cartography workflow: maps of a research field, gaps checked by the Tribunal, dossiers with P(open), and a watchlist.

```sh
cd web
npm install
npm run dev        # http://localhost:5173
npm run build      # type-check and build to web/dist
```

## Status

The UI runs on **demo data** generated in the browser (`src/data/seed.ts`, `src/data/generate.ts`). Papers, authors and quotes are synthetic, and every screen that shows them carries a "Demo" label. The shapes in `src/data/types.ts` follow the API in the design doc, so wiring the backend means replacing the store's demo functions with calls to `/api/...`; Vite already proxies `/api` to the FastAPI server on port 8000.

## Screens

| Route | Screen |
| --- | --- |
| `/` | Your maps, with changes since the last visit |
| `/new` | Start a map from a topic, goal and year range |
| `/p/:id/scope` | Confirm the dimensions before anything is built |
| `/p/:id/build` | Live build: finding papers, reading, looking for gaps, checking prior work, writing reports |
| `/p/:id` | The field map and ranked gaps |
| `/p/:id/gaps/:gapId` | Gap report: abstract, evidence, references, how likely it is still open |
| `/watchlist` | Gaps you follow and what changed |

## Research assistant

A side panel on every map and gap report ("Ask about this map"). It answers only from the map in view, cites every paper it uses, and says so when the map has no answer. It can also change the view, for example "compare by language" or "show only conflicting findings".

For now the answers are computed in the browser from the demo data (`src/data/assistant.ts`). The real version should send the same context to `/api/query` and return the same `Reply` shape: text with `[n]` citation markers, a source list, links, and an optional map command.

## Visual language

The look is a journal page. Maps are printed figures in grayscale ink with numbered captions; gaps are marked in an editor's red pen. Gap reports read like a short article: abstract, numbered sections, a reference list. Type: Source Serif 4 for headings and reading text, Source Sans 3 for controls. Wording avoids internal terms: "likely still open" instead of P(open), "checking prior work" instead of the Tribunal. Tokens live in `src/styles/tokens.css`, with a dark theme.
