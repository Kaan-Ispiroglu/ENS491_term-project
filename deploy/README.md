# Deploying ResearchLens on a VPS

This guide puts the whole app on one small Linux server with Docker: the API,
the web UI, and Caddy, which serves the UI over HTTPS and forwards `/api` to the
API. You need a server (any provider: Hetzner, DigitalOcean, Linode, AWS Lightsail),
a domain name you control, and your `.env` values (MongoDB Atlas URI, API keys).

## 1. Create the server

1. Create an Ubuntu 24.04 LTS server with at least 2 GB RAM. Note its public IPv4 address.
2. Add your SSH key when creating it (most providers ask for this). Password login is not needed.
3. Connect from your computer: `ssh root@YOUR_SERVER_IP`.

## 2. Install Docker

Run these on the server:

```sh
apt-get update && apt-get install -y ca-certificates curl git
curl -fsSL https://get.docker.com | sh
docker --version && docker compose version
```

Both commands should print a version number.

## 3. Point your domain at the server

In your domain registrar's DNS settings, create an **A record**:

| Name | Type | Value |
| --- | --- | --- |
| `app` (or `@` for the bare domain) | A | `YOUR_SERVER_IP` |

Wait until `ping app.example.com` answers from the server's IP (usually minutes).
Caddy needs this before it can get an HTTPS certificate. Ports 80 and 443 must be
open: most providers allow them by default; check the firewall if not.

## 4. Get the code

```sh
git clone https://github.com/YOUR_ORG/ENS491_term-project.git /opt/researchlens
cd /opt/researchlens
```

## 5. Create the configuration

```sh
cp .env.example .env
nano .env
```

Fill in at least:

- `DOMAIN=app.example.com` (the name from step 3, no `https://`)
- `WEB_ORIGIN=https://app.example.com`
- `MONGODB_URI=` (your Atlas connection string; add the server's IP to the Atlas network access list)
- `OPENALEX_API_KEY=` and `SEMANTIC_SCHOLAR_API_KEY=`
- at least one LLM key (`GEMINI_API_KEY`, `GROQ_API_KEY` or `MISTRAL_API_KEY`)

Save with Ctrl+O, Enter, then Ctrl+X. Never commit `.env`.

The snapshot folder must be writable by the API container (it runs as uid 1000):

```sh
mkdir -p data && chown 1000:1000 data
```

## 6. Start

```sh
docker compose up -d --build
```

The first build takes a few minutes. Check that both services are running:

```sh
docker compose ps
```

Then open **https://app.example.com/api/health** (the API port is not published on the host, so check through Caddy) in a browser. It should return JSON
that reports MongoDB and the LLM providers as healthy. Open **https://app.example.com**
to see the UI. The first HTTPS request can take a few seconds while Caddy obtains the certificate.

## 7. Update (redeploy a new version)

```sh
cd /opt/researchlens
git pull
docker compose up -d --build
```

Changes to `.env` take effect after `docker compose up -d` (no rebuild needed).

## 8. Logs and troubleshooting

```sh
docker compose logs -f api      # backend: build progress, errors
docker compose logs -f caddy    # HTTPS, proxying
docker compose restart api      # after changing .env
```

- **Certificate not issued:** the DNS A record does not point at this server yet, or ports 80/443 are blocked. Check with `dig +short app.example.com`.
- **`/api/health` shows MongoDB down:** the Atlas network access list must include the server's IP.
- **Build fails with "no language model":** no LLM key is set in `.env`.

## 9. Backups

The API keeps its in-memory data as a snapshot in `./data/store.json` when no
`MONGODB_URI` is set. With Atlas (the intended setup), Atlas backups cover the data
and this folder only holds a cache. Back it up anyway:

```sh
cd /opt/researchlens
tar czf ~/researchlens-data-$(date +%F).tar.gz data .env
```

Copy the archive off the server (`scp`, or your provider's snapshot feature). The
archive contains your `.env`, so store it as carefully as the secrets themselves.

To restore, stop the stack (`docker compose down`), unpack the archive into
`/opt/researchlens`, and start it again.

## Alternatives

**Render** (`render.yaml`) is a hosting platform that runs the API as a Python web
service and the UI as a static site from a single config file. Connect the GitHub
repository, enter the secret values in the dashboard, and it deploys on every push.

**Railway** (`railway.json`) is a platform that builds the root `Dockerfile` and runs
the API with a health check. Create a project from the repository, set the variables
from `.env.example`, and deploy the UI separately (for example on Vercel, which
serves static single-page apps and hosts the `web/` folder).

Both alternatives need `VITE_API_URL` set to the public API URL when the UI is built,
and `WEB_ORIGIN` set to the UI URL so the API accepts requests from it.
