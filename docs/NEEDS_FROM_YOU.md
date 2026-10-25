# What I need from you

Written 2026-10-25 by the overnight build session. Items are ordered by how much they unblock. Each says what to do, how long it takes, and what it changes.

## 1. ~~Click the OpenAlex activation email~~ — done 2026-10-25, key works ($1/day)

I requested a free OpenAlex API key for ispiroglukaan@gmail.com and put it in `.env` as `OPENALEX_API_KEY`. It works only after you click the button in the email titled **"Activate your OpenAlex API key"** (the link expires 2026-11-01).

- Without it: every request shares a $0.10/day budget with your whole network (about one small build a day). The backend notices a refused key and continues without it automatically.
- With it: $1/day of your own, about 10 full builds a day.

Nothing else to change after clicking.

## 2. Semantic Scholar API key (5 minutes, optional this term)

Request at https://www.semanticscholar.org/product/api#api-key-form and put it in `.env` as `SEMANTIC_SCHOLAR_API_KEY`. The pipeline does not depend on it (both search channels are OpenAlex); it is an optional third source for checking prior work. Approval can take days, so request it early.

## 3. LLM providers — status of the keys copied from PersonalAssistant/.env

| Provider | Status on 2026-10-25 | Action |
| --- | --- | --- |
| Groq (`gpt-oss-120b`, `gpt-oss-20b`) | Works | none |
| Gemini (`2.5-flash`, `3-flash-preview`, `3.1-flash-lite`) | Works | none |
| Cerebras | HTTP 402 "payment required" | Optional: check the billing tab on cloud.cerebras.ai; the router skips it automatically |
| NVIDIA NIM | The default model was retired; others timed out | Optional: set `NVIDIA_MODELS=<a model id that works for your account>` |
| OpenRouter | **On as last fallback** with `anthropic/claude-haiku-5.5` (your choice, 2026-10-25). A full 600-paper build cost ~$0.18 and took 9 min instead of ~43 | Key has a $50 limit set on OpenRouter; remove `OPENROUTER_MODELS` from `.env` to go free-only |
| Mistral | No key | Optional: free key at console.mistral.ai → `MISTRAL_API_KEY` |

Free tiers rate-limit per model, so the router spreads load over several models and falls back automatically. The response cache means a rebuild of the same topic costs nothing.

## 4. MongoDB (only when you want to host it)

Not needed to develop: without `MONGODB_URI` the backend keeps everything in memory and saves it to `data/store.json` every 30 seconds and after each build step. For hosting, either:

- **MongoDB Atlas free cluster** (5 minutes): create a cluster at mongodb.com/atlas, a database user, allow your server's IP, copy the `mongodb+srv://…` string into `MONGODB_URI`.
- or run MongoDB next to the app on the VPS (one more service in `docker-compose.yml`; ask and I will add it).

## 5. Decisions (no rush, but they block the items named)

- [ ] **Auth provider** (blocks sign-in, which we agreed to do last): Supabase Auth or Clerk. The backend already verifies any provider's tokens through `AUTH_JWKS_URL` (+ `AUTH_AUDIENCE`, `AUTH_ISSUER`); with it empty, everyone is the single local user "dev". Once you pick, the web sign-in screen is a small task.
- [ ] **Hosting:** you said a VPS. `deploy/README.md` has the steps (Docker Compose + Caddy for HTTPS). You need: a VPS (any provider, 1 GB RAM is enough), a domain or subdomain pointed at it. Render/Railway/Vercel configs exist too; they are hosting services that run the app for you without managing a server.
- [ ] **The 3 evaluation topics** (from different fields). The offline test corpus is LLM hallucination detection; that could be topic 1.
- [ ] **Final demo/report date** (plan assumes the week of 2027-01-04).
- [ ] **Team members and who owns pipeline / platform / evaluation** (PLAN.md §5).
- [ ] **GPU/credits request** (feasibility report) — submit by 2026-11-08.
- [ ] **Dark-mode map ramp** — kept as is (dense cells are light in dark mode). Say if you want "darker = more papers" in both themes.
- [ ] **Push and PR:** everything is committed locally on `redesign/gap-cartography`, nothing pushed (as you asked). When you are happy: `git push -u origin redesign/gap-cartography && gh pr create`.

## 6. Things only a human can judge

See `docs/TESTING_TODO.md` for the checks that need your eyes (gap quality on a real topic, wording, the live build screen).
