# ResearchLens on the home NUC

The live app runs on Kaan's Intel NUC (hostname `nuc`, LAN 192.168.1.43), next to
other services, and is public at **https://researchlens.tailebfbfc.ts.net** through
Tailscale Funnel. Visitors don't need Tailscale, and no router ports are open: a
Tailscale container on the NUC holds an outgoing connection, and Funnel sends
visitors' requests back through it, so it works behind CGNAT too.

```
visitor ──HTTPS──▶ Tailscale Funnel ──▶ tailscale container ──HTTP──▶ caddy:80 ──/api──▶ api:8000
                                          (researchlens node)          (UI files)
```

Files:

- `compose.yml`: adds the `tailscale` service and moves Caddy's port to `LAN_BIND:8200`
  (plain HTTP, for checking from home; TLS is done by Funnel).
- `serve.json`: the Funnel config (HTTPS on 443, everything to `caddy:80`).
- `autodeploy.sh` + `researchlens-deploy.{service,timer}`: auto-deploy from `main` (below).

## Deploying: merge to `main`

Every 2 minutes the NUC checks GitHub. When `main` has a new commit and CI (backend
tests + web build) has passed on it, the NUC checks it out, rebuilds and checks
health; if the new version is not healthy it goes back to the previous commit.
Expect the change live 2–5 minutes after the merge. A commit whose CI fails is
skipped until the next commit.

The NUC pulls; GitHub never connects to it, so no secrets are stored in GitHub and
no self-hosted runner runs code from pull requests (the repo is public).

```sh
journalctl -u researchlens-deploy -n 30          # on the NUC: what the deploys did
sudo systemctl start researchlens-deploy         # check now instead of waiting
~/researchlens/deploy/nuc/autodeploy.sh --force  # deploy origin/main now, skip the CI wait
cat ~/.local/state/researchlens/deployed         # commit that is live
```

The timer is a system unit running as `jarvis` (so it has the `docker` group). To
install or update it after changing the unit files:

```sh
sudo cp ~/researchlens/deploy/nuc/researchlens-deploy.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now researchlens-deploy.timer
```

`~/researchlens` is a git checkout of `main`; don't edit files there, the next
deploy resets them. `.env` and `data/` are untracked and kept.

## The NUC's `.env` (`~/researchlens/.env`, mode 600)

Same keys as `.env.example`, plus:

```sh
COMPOSE_FILE=docker-compose.yml:deploy/nuc/compose.yml
LAN_BIND=192.168.1.43
DOMAIN=:80                                   # Caddy serves plain HTTP; Funnel does TLS
WEB_ORIGIN=https://researchlens.tailebfbfc.ts.net
TS_AUTHKEY=tskey-auth-...                    # one-time; only used for the first login
```

The Tailscale login lives in the `tailscale_state` volume, so the auth key is not
needed again unless that volume is deleted. Then make a new one-time, non-ephemeral
key in the Tailscale admin console (Settings → Keys) and put it in `TS_AUTHKEY`.

## Everyday commands

```sh
ssh -i ~/.ssh/jarvis_nuc jarvis@192.168.1.43   # from home (LAN)
cd ~/researchlens
docker compose ps                          # api, caddy, tailscale should be up
docker compose logs -f api                 # backend logs
docker compose exec tailscale tailscale funnel status
```

From home without Tailscale: http://192.168.1.43:8200.

## Notes

- Sign-in is off (`AUTH_JWKS_URL` empty): everyone is the user "dev" and sees every map.
- Without `MONGODB_URI` the data is the snapshot in `~/researchlens/data/store.json`.
- Docker was installed on the NUC for this (official apt repo); Jarvis and the study
  tracker run outside Docker and are not affected.
