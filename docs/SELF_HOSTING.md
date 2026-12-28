# Self-Hosting Guide

`ipynb-to-mlops-agent` supports **both** deployment modes from the exact same repository:

| Mode | Where it runs | Best for | URL / Entry |
| --- | --- | --- | --- |
| **Hosted Cloud (existing)** | Azure Container Apps + Azure Blob (`mlopsagentstore2026`) | Zero-setup multi-tenant access with BYOK LLM keys | https://ipynb-to-mlops-agent-app.politestone-56ec275d.centralindia.azurecontainerapps.io |
| **Self-Hosted (Simple)** | Your Mac / Linux / VM via Docker Compose | Private single-user or offline Ollama usage | `http://127.0.0.1:8000` |
| **Self-Hosted (Full)** | Your VPS / on-prem server (Postgres + Redis + worker) | Team/company production workloads with durable queues | `http://127.0.0.1:8000` or `https://<your-domain>` |

Keeping both means your hosted Azure deployment stays completely unchanged while anyone can clone the repo and run their own isolated server on private infrastructure.

## Prerequisites

- Docker Engine + Docker Compose v2 (`docker compose version`)
- Either a cloud OpenAI-compatible API key (`OPENAI`, `Groq`, `Azure OpenAI`, or BYOK in the UI) **or** [Ollama](https://ollama.com) running locally on the host.

## Option 1 — Quick Single-User Self-Host (SQLite)

```bash
git clone https://github.com/samba18071-bot/ipynb-to-mlops-agent.git
cd ipynb-to-mlops-agent
./scripts/self-host.sh
```

- Uses `AUTH_MODE=optional`, SQLite (`./workspaces/jobs.db`), and local artifact storage (`./workspaces/`).
- Add your `LLM_API_KEY` (and optional `LLM_BASE_URL` / `LLM_MODEL`) in `.env` — or enter it inside the UI via **Configure LLM** (BYOK).
- Open `http://127.0.0.1:8000`.

### Fully Offline Self-Host with Ollama

```bash
# On the host machine:
ollama pull qwen2.5-coder:7b

# Start self-hosted control plane wired to host.docker.internal:11434/v1:
./scripts/self-host.sh --ollama qwen2.5-coder:7b
```

`docker-compose.yml` includes `extra_hosts: ["host.docker.internal:host-gateway"]` so Linux and macOS Docker hosts both reach host Ollama directly.

## Option 2 — Production Team Self-Host (PostgreSQL + Redis + Worker)

```bash
./scripts/self-host.sh --full --team
```

What this starts via `docker-compose.yml` + `docker-compose.selfhost.yml`:
- `mlops-agent` built with `requirements-prod.txt` (`psycopg[binary]`, `redis`, `boto3`)
- `postgres:16-alpine` (durable jobs & hashed API keys)
- `redis:7-alpine` (durable job queue)
- `mlops-worker` (`python -m src.worker`, horizontally scalable with `--scale mlops-worker=3`)
- Generates random `POSTGRES_PASSWORD` and `ADMIN_API_KEY` inside `.env` (`chmod 600`) without printing them to stdout.
- Sets `AUTH_MODE=required` so every team member gets an isolated tenant workspace (`ALLOW_SELF_SIGNUP=true` by default; set `false` for invite-only).

## Option 3 — Public HTTPS on Your Own Domain (Caddy TLS)

Point DNS `A` / `AAAA` for `mlops.example.com` to your VPS (open ports `80` and `443`), then run:

```bash
./scripts/self-host.sh --full --team --tls mlops.example.com
```

`Caddyfile` handles automatic Let's Encrypt TLS certificates, 30 MB upload limits, security headers, and `flush_interval -1` so Server-Sent Events (`/api/v1/pipeline/jobs/{id}/events`) stream without buffering.

## Optional Flags

- `--port 9000` — bind local API on `127.0.0.1:9000` instead of `8000`.
- `--dry-run` — print the exact `docker compose` command without modifying `.env` or launching containers.

## Optional S3 / MinIO / Azure Blob Object Storage

In `.env` (from `.env.selfhost.example`):
- **S3 / MinIO / Cloudflare R2:** set `STORAGE_BACKEND=s3`, `S3_BUCKET=...`, `S3_REGION=...`, and optional `S3_ENDPOINT_URL=...` (standard AWS credential env vars or IAM role).
- **Azure Blob Storage:** set `STORAGE_BACKEND=azure`, `AZURE_STORAGE_CONTAINER=mlops-artifacts`, and `AZURE_STORAGE_CONNECTION_STRING=...`.

## Operations: Upgrade, Backup & Restore

- **Upgrade:**
  ```bash
  git pull
  ./scripts/self-host.sh --full   # or omit --full for simple mode
  ```
- **Backup (Simple mode):** back up `./workspaces/` (`jobs.db` + generated repos).
- **Backup (Full mode):**
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.selfhost.yml --profile full exec -T postgres \
    pg_dump -U mlops mlops > backup.sql
  tar -czf workspaces-backup.tar.gz workspaces/
  ```
- **Stop:**
  ```bash
  docker compose -f docker-compose.yml -f docker-compose.selfhost.yml --profile full down
  ```
  (Add `-v` only if you want to permanently wipe Postgres/Caddy volumes.)

## Security Checklist

- Keep `.env` at `chmod 600` and never commit it.
- Always pass `--team` (`AUTH_MODE=required`) if binding beyond `127.0.0.1` or enabling `--tls`.
- Keep `BIND_HOST=127.0.0.1` when fronting with Caddy or nginx so port `8000` is not exposed directly.
- Set `ALLOW_SELF_SIGNUP=false` for private invite-only company servers.
