# ipynb-to-mlops-agent

FastAPI control plane orchestrated with **LangGraph** that ingests a Jupyter Notebook (`.ipynb`), parses it safely without executing untrusted cells, refactors it into a modular MLOps repository with bounded AST/lint validation, a **14-check Judge**, optional **isolated Docker sandbox smoke verification**, SQLite-backed **async jobs + SSE live streaming**, and a built-in zero-CDN **Web UI**. Packages outputs with MLflow 2.x/3.x + DVC (`dvc.yaml`) + multi-stage non-root Docker + GitHub Actions (Azure OIDC), exporting a downloadable `.zip` or opening a GitHub Pull Request.

## Two Ways to Run: Hosted Cloud vs. Self-Hosted

- **Hosted Cloud (Azure Container Apps — live):** https://ipynb-to-mlops-agent-app.politestone-56ec275d.centralindia.azurecontainerapps.io (`AUTH_MODE=required`, BYOK LLM keys, Azure Blob persistence).
- **Self-Hosted (Your Mac / Linux / VPS / On-Prem):** Run your own isolated instance via `./scripts/self-host.sh` (supports SQLite simple mode, `--full` PostgreSQL + Redis + worker, `--team` auth, `--tls <domain>` Caddy HTTPS, and `--ollama <model>` fully offline). See [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md).

## Dual Pipelines: MLOps & LLMOps + Monitoring

Select **`mlops`** or **`llmops`** right in Step 1 (or via `pipeline_mode` form field on `POST /api/v1/pipeline/upload`). Each pipeline uses its own LangGraph workflow, 14-check Judge, deterministic templates, and Prometheus monitoring stack:

- **MLOps Pipeline (`.ipynb`, `.pkl`, `.zip`):** FastAPI + MLflow 2.x/3.x + DVC + `src/monitoring.py` (prediction latency, error rate & z-score drift alerts) + `monitoring/prometheus.yml` + `monitoring/alerts.yml` + OIDC CI/CD.
- **LLMOps Pipeline (`.ipynb`, `.py`, `.zip`):** FastAPI (`/health`, `/chat`, `/metrics`, `/monitor`) + **Prompt Registry** (`prompts/registry.yaml`) + **Safety Guardrails** (`src/guardrails.py`: injection block + PII redaction) + **LLM Observability** (`src/llm_observability.py`: tokens, latency, USD cost, JSONL traces) + **Offline Eval Gate** (`evals/eval_suite.py` executed in CI before deploy!) + `monitoring/prometheus.yml` + `monitoring/alerts.yml` (`HighLLMErrorRate`, `HighLLMLatency`, `LLMCostSpike`).
- **Control-Plane Live Monitoring:** Click **Monitoring** in the top bar (backed by `GET /api/v1/monitoring/summary` and Prometheus `GET /metrics`) for side-by-side MLOps & LLMOps run health, token usage bar, latency, estimated spend, and recent call metadata traces (zero prompt/secret text logged).

## Architecture (LangGraph)

`START -> ingest -> refactor -> validate <-> repair -> judge <-> repair -> sandbox <-> debug -> package -> END`

1. **Safe Ingestion (`ingest`):** Parses `.ipynb` with `nbformat` (stripping outputs, magics, Colab calls, paths, and GPU assumptions) **or** statically inspects uploaded `.pkl` model artifacts with `pickletools.genops()` (never unpickling untrusted code on the control plane; blocks dangerous executable globals like `os.system`, `subprocess`, `eval`/`exec`, and `__import__`, extracts framework/feature hints, and bundles validated artifacts at `models/model.pkl`). Emits `NotebookIR`.
2. **AI Refactoring Agent (`refactor`):** Calls an OpenAI-compatible LLM (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MAX_TOKENS`) to generate `src/data.py`, `src/train.py`, `src/predict.py`, `app/main.py`, and `tests/test_smoke.py`. Deterministic templates (`Dockerfile`, `.dockerignore`, `.dvcignore`, `dvc.yaml`, `requirements.txt`, `src/mlflow_utils.py`, `.github/workflows/ci-cd.yml`) are rendered separately and protected from LLM overrides.
3. **Static & Security Validation (`validate`):** Checks path safety, AST syntax, forbidden patterns (`eval`/`exec`/`os.system`, leftover magics, `google.colab` imports, and hardcoded secrets).
4. **14-Check Judge Gate (`judge`):** AST/YAML-verifies required artifacts, `GET /health` & `POST /predict` routes, MLflow import, Pydantic `BaseModel` schemas, zero leaked hardcoded paths, multi-stage non-root `Dockerfile`, valid parsed YAML OIDC + `environment: production` GitHub Actions (`azure/login@v2` step + `workflow_dispatch`), `test_*` smoke tests, normalized `requirements.txt` packages, no import-time `joblib/pickle/torch.load()`, Pydantic v2 validators / modern XGBoost args, FastAPI `lifespan` (no `@app.on_event`), no `.fit_transform()` leakage before `train_test_split()`, and robust `pd.to_datetime()` parsing (no `.str.split("/")`).
5. **Bounded Self-Repair (`repair`):** Sends compact targeted repair prompts back to the LLM (up to `MAX_REPAIR_RETRIES=3`), merging partial fixes safely while protecting infra templates.
6. **Isolated Sandbox Tester & Self-Healing Debugger (`sandbox` ⇄ `debug`):** When `ENABLE_SANDBOX_VERIFY=true`, executes `pytest -q tests/test_smoke.py` inside a locked-down ephemeral Docker container (`--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt no-new-privileges`, `--user 10001:10001`, `--memory=512m`, `--cpus=1`, read-only repo mount). On failure, the `debug` node scrubs secrets, parses the traceback, patches **only** failing `.py` files (never protected infra templates), re-runs `validate` + `judge`, and loops back to `sandbox` (up to `MAX_DEBUG_RETRIES=2`). For hosted cloud PRs, the **GitHub Actions Auto-Debugger** (`POST /api/v1/pipeline/jobs/{job_id}/ci-debug` or `auto_debug=true` on `/deploy`) fetches failing Actions logs, pushes a verified fix commit to the PR branch (never `main`), and keeps watching CI.
7. **Packaging (`package`):** Persists job state in SQLite (`workspaces/jobs.db`), writes isolated workspaces to `workspaces/<job_id>/`, emits `diff_report.json`, and builds a downloadable `.zip` archive (with optional GitHub PR publishing).

## Running Locally (Docker Compose or Uvicorn)

```bash
cd ipynb-to-mlops-agent
cp .env.example .env
# Option A: Docker Compose
docker compose up --build

# Option B: Python venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

## Production Persistence, Object Storage & Durable Workers

- **Database (`DATABASE_URL`):** Supports **SQLite** by default locally and **PostgreSQL** (`postgresql://...`) via `requirements-prod.txt` (`psycopg[binary]`).
- **Object Storage (`STORAGE_BACKEND`):** Supports `local`, **`azure`** (`AZURE_STORAGE_CONNECTION_STRING`, `AZURE_STORAGE_CONTAINER`), and **`s3`** (`S3_BUCKET`, `S3_REGION`, optional `S3_ENDPOINT_URL` for MinIO/R2). When running Azure Blob without Postgres, atomic `jobs.db` snapshots (`sqlite3.Connection.backup()`) are restored on cold start and synced after job, secret, and CI/CD state mutations.
- **Encrypted BYOK Vault (`SECRETS_ENCRYPTION_KEY`):** Optional Fernet encryption (`cryptography`) persists per-tenant LLM/GitHub keys encrypted at rest in `tenant_secrets` (SQLite/Postgres) so credentials survive container restarts and share across replicas. Leave blank for memory-only mode.
- **Distributed Queue (`REDIS_URL`):** Enqueues uploads to Redis and processes them via `python -m src.worker` (scales horizontally across worker replicas).
- **Full production stack locally:**
  ```bash
  docker compose --profile full up --build
  ```
- **Post-deploy health gates:** Generated and control-plane `ci-cd.yml` workflows automatically run `curl -sf --retry 8 https://<fqdn>/health` (and `/ready`) after `az containerapp update`.

## Enterprise / Cloud Multi-User Mode

When hosted publicly (e.g., Azure Container Apps):
- Set `AUTH_MODE=required` and `ALLOW_SELF_SIGNUP=true` (plus a random `ADMIN_API_KEY`).
- Leave `LLM_API_KEY` empty so every user brings their own OpenAI-compatible key (**BYOK** — Groq, OpenAI, Azure OpenAI, Ollama) kept strictly in memory per tenant.
- Each workspace receives an isolated tenant ID, SHA-256 hashed API key (`mlops_...`), HttpOnly session cookie, per-tenant sliding-window rate limits, and isolated job/GitHub access (`403` cross-tenant block).
- Supports **`.ipynb`**, **`.pkl`** (statically inspected via `pickletools.genops()`), and **`.zip` multi-file project archives** (`.ipynb`, `.py`, `.pkl`, `requirements.txt`, zip-slip/zip-bomb protected, up to 25 MB).
- Observability: structured JSON request logs with `X-Request-ID`, `GET /health` (liveness), `GET /ready` (DB readiness), and Prometheus `GET /metrics`.
- Enterprise Governance: **RBAC & Scoped API keys** (`owner`, `admin`, `developer`, `viewer` via `/api/v1/auth/keys`), immutable **Audit Logs** (`GET /api/v1/audit/logs?format=csv|json`), **Stripe Billing & Quota Metering** (`GET /api/v1/billing/usage`, `POST /api/v1/billing/webhook` HMAC verification), **GitHub OAuth SSO** (`/api/v1/auth/oauth/github/start`), and admin **Retention Purge** (`DELETE /api/v1/admin/retention/purge`).
- Supply-Chain CI Security: GitHub Actions runs **Bandit SAST** (`bandit -r app src -ll -q`) and **`pip-audit`** dependency checks alongside `pytest`.

Open `http://127.0.0.1:8000/` for the built-in Web UI (drag-and-drop upload, live animated LangGraph flowchart over SSE, recent SQLite jobs, judge scorecard, file preview browser, `.zip` download, and GitHub PR modal).

Run the offline test suite (uses mocked LLM responses):

```bash
pytest -v
```

## API Endpoints

- `GET /` — Built-in zero-CDN Web UI
- `GET /health` — Service health and version
- `GET /api/v1/pipeline/config` — Non-secret UI capability flags
- `GET /api/v1/pipeline/graph` — Compiled LangGraph Mermaid flowchart
- `POST /api/v1/pipeline/upload` — Upload `.ipynb` (`multipart/form-data`, max 10 MB). Returns **`202 Accepted`** asynchronously by default (pass `?sync=true` for blocking `200 OK`).
- `GET /api/v1/pipeline/jobs` — List recent jobs (SQLite + legacy workspace fallback)
- `GET /api/v1/pipeline/jobs/{job_id}` — Job status, stage logs, warnings, judge/sandbox verdict, and file previews
- `GET /api/v1/pipeline/jobs/{job_id}/events` — Server-Sent Events (`text/event-stream`) streaming live stage transitions
- `GET /api/v1/pipeline/jobs/{job_id}/download` — Download packaged MLOps repo as `.zip`
- `DELETE /api/v1/pipeline/jobs/{job_id}` — Delete a tenant-owned job, workspace, and Blob archive
- `POST /api/v1/pipeline/jobs/{job_id}/deploy` — Push to a GitHub branch and open a PR (supports `gate_on_ci=true` and `auto_debug=true`)
- `POST /api/v1/pipeline/jobs/{job_id}/ci-debug` — Trigger the self-healing GitHub Actions PR auto-debugger on a failed PR branch

## Multi-Cloud CI/CD Targets (GitHub GHCR, Azure, AWS & GCP)

Click **Cloud Accounts** in the top bar to link your **Azure**, **AWS**, and/or **GCP** accounts via **passwordless OIDC federation** (encrypted per tenant in `tenant_secrets`). With GitHub connected, click **Sync to GitHub Repo** to encrypt and upload secrets (via libsodium `SealedBox`) + Actions variables directly into your repo.

Select any combination of deployment targets (`deploy_targets=ghcr,azure,aws,gcp`) when uploading:
- **PR runs (`pull_request`)** always execute `test` (plus `eval_suite.py` in LLMOps mode) safely without deploying.
- **Merging to `main` (`push` / `workflow_dispatch`)** runs tests followed by all selected build & deploy jobs:
  - **GitHub Packages (`ghcr`):** Publishes `ghcr.io/<owner>/<repo>:<sha>` using `GITHUB_TOKEN` (`packages: write`) — zero extra secrets needed.
  - **Azure Container Apps (`azure`):** OIDC (`azure/login@v2`) → ACR → Container Apps update + `/health` gate (`environment: production`).
  - **AWS App Runner / ECR (`aws`):** OIDC (`aws-actions/configure-aws-credentials@v4`) → ECR → App Runner update (`environment: production`).
    - **Secrets:** `AWS_ROLE_ARN` · **Variables:** `AWS_REGION`, `AWS_ECR_REPOSITORY`, `AWS_APPRUNNER_SERVICE_ARN`
  - **GCP Cloud Run / Artifact Registry (`gcp`):** Workload Identity Federation OIDC (`google-github-actions/auth@v2`) → Artifact Registry → Cloud Run deploy + `/health` gate (`environment: production`).
    - **Secrets:** `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_SERVICE_ACCOUNT` · **Variables:** `GCP_PROJECT_ID`, `GCP_REGION`, `GCP_ARTIFACT_REGISTRY_REPO`, `GCP_CLOUD_RUN_SERVICE`

## Configuring Azure OIDC & GitHub Actions

Generated repositories include `.github/workflows/ci-cd.yml` with least-privilege permissions (`contents: read` at workflow level, `id-token: write` scoped to `build-and-push` and `deploy`), **OIDC federated credentials** (`azure/login@v2`), `workflow_dispatch`, and a **manual approval gate** (`environment: production`):

1. In Azure Entra ID, create an App Registration with Federated Credentials for your GitHub repository (`main` branch and `production` environment) and grant it `AcrPush` on your ACR + `Contributor` on your Azure Container App.
   - **Important (GitHub immutable-ID OIDC claims):** Newer GitHub repos send `repo:<owner>@<owner_id>/<repo>@<repo_id>:ref:refs/heads/main` and `repo:<owner>@<owner_id>/<repo>@<repo_id>:environment:production` as the `sub` claim. If `azure/login@v2` returns `AADSTS700213`, copy the exact `subject claim` printed in the workflow log into your federated credentials.
   - **Express environments:** Azure Container Apps express environments do not support system-assigned managed identity for ACR pulls; configure ACR credentials via `az containerapp create --registry-server ... --registry-username ... --registry-password ...` (or a user-assigned identity).
2. In GitHub **Settings -> Secrets and variables -> Actions**:
   - **Secrets:** `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`
   - **Variables:** `AZURE_ACR_NAME`, `AZURE_CONTAINER_APP`, `AZURE_RESOURCE_GROUP`
3. In GitHub **Settings -> Environments**, create an environment named `production` and optionally add **Required reviewers** to pause before deployment.

## Refactor Verifier (Isolated Docker Equivalence Check)

Build the non-root, network-isolated verifier image once:

```bash
docker build -t ipynb-mlops-verifier:local -f Dockerfile.verifier .
```

Run standalone verification against an original `.ipynb`, refactored folder or `.zip`, dataset, and optional config:

```bash
python -m src.verifier.cli \
  --notebook original.ipynb \
  --refactored ./refactored_repo \
  --dataset dataset.csv \
  --config verifier_config.yaml \
  --out-dir ./verifier_out
```

Exit codes: `0` (`MATCH`), `1` (`MISMATCH`), `2` (`INCONCLUSIVE` — e.g., non-deterministic notebook or unavailable Docker sandbox). Never executes untrusted code on the host.

## Onboarding a Brand-New Repo to Azure OIDC

Azure Entra ID forbids repo wildcards and caps apps at 20 federated credentials. Use the helper script to add credentials (or auto-create a dedicated Entra app when full), enable Actions write permission for GHCR, and sync secrets/vars in one command:

```bash
./scripts/setup_azure_oidc_repo.sh <owner/repo> <container-app-name> [resource-group] [acr-name]
```
