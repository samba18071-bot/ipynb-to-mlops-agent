#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT_DIR}"

HOSTED_URL="https://ipynb-to-mlops-agent-app.politestone-56ec275d.centralindia.azurecontainerapps.io"
MODE="simple"
TEAM_AUTH=0
TLS_DOMAIN=""
APP_PORT=""
OLLAMA_MODEL=""
DRY_RUN=0

usage() {
  cat <<'EOF'
Usage: ./scripts/self-host.sh [OPTIONS]

Run your own self-hosted ipynb-to-mlops-agent instance alongside the hosted Azure cloud app.

Options:
  --simple           SQLite + local storage + single container (default)
  --full             PostgreSQL + Redis + dedicated worker (uses docker-compose.selfhost.yml)
  --team             Enable AUTH_MODE=required and generate ADMIN_API_KEY in .env (not echoed)
  --tls <domain>     Enable Caddy automatic HTTPS reverse proxy for <domain>
  --port <port>      Host port bound on 127.0.0.1 (default: 8000)
  --ollama <model>   Configure local host Ollama OpenAI-compatible endpoint (e.g. qwen2.5-coder:7b)
  --dry-run          Print planned mode and docker compose command without writing .env or starting
  -h, --help         Show this help message

Examples:
  ./scripts/self-host.sh
  ./scripts/self-host.sh --ollama qwen2.5-coder:7b
  ./scripts/self-host.sh --full --team
  ./scripts/self-host.sh --full --team --tls mlops.example.com
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --simple) MODE="simple"; shift ;;
    --full) MODE="full"; shift ;;
    --team) TEAM_AUTH=1; shift ;;
    --tls)
      [[ $# -ge 2 ]] || { echo "Error: --tls requires a domain argument." >&2; exit 1; }
      TLS_DOMAIN="$2"; shift 2 ;;
    --port)
      [[ $# -ge 2 ]] || { echo "Error: --port requires a port argument." >&2; exit 1; }
      APP_PORT="$2"; shift 2 ;;
    --ollama)
      [[ $# -ge 2 ]] || { echo "Error: --ollama requires a model name." >&2; exit 1; }
      OLLAMA_MODEL="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -n "${APP_PORT}" ]] && ! [[ "${APP_PORT}" =~ ^[0-9]+$ ]]; then
  echo "Error: --port must be numeric." >&2
  exit 1
fi

gen_secret() {
  if command -v openssl >/dev/null 2>&1; then
    openssl rand -hex 24
  else
    python3 -c "import secrets; print(secrets.token_hex(24))"
  fi
}

get_env_val() {
  local key="$1"
  [[ -f .env ]] || return 0
  awk -F= -v k="$key" '$1 == k { sub(/^[^=]*=/, ""); print; exit }' .env
}

set_env_val() {
  local key="$1"
  local val="$2"
  local tmp
  tmp="$(mktemp)"
  chmod 600 "$tmp"
  if [[ -f .env ]]; then
    awk -v k="$key" -v v="$val" '
      BEGIN { found = 0 }
      $0 ~ ("^" k "=") { print k "=" v; found = 1; next }
      { print }
      END { if (!found) print k "=" v }
    ' .env > "$tmp"
  else
    printf '%s=%s\n' "$key" "$val" > "$tmp"
  fi
  mv "$tmp" .env
  chmod 600 .env
}

COMPOSE_ARGS=(-f docker-compose.yml)
if [[ "${MODE}" == "full" ]]; then
  COMPOSE_ARGS+=(-f docker-compose.selfhost.yml --profile full)
fi
if [[ -n "${TLS_DOMAIN}" ]]; then
  COMPOSE_ARGS+=(--profile tls)
fi

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo "Mode: ${MODE} | Team Auth: ${TEAM_AUTH} | TLS: ${TLS_DOMAIN:-off} | Ollama: ${OLLAMA_MODEL:-unchanged}"
  echo "Command: docker compose ${COMPOSE_ARGS[*]} up -d --build"
  echo "Hosted cloud URL (unchanged): ${HOSTED_URL}"
  exit 0
fi

if ! command -v docker >/dev/null 2>&1 || ! docker compose version >/dev/null 2>&1; then
  echo "Error: Docker with Compose v2 is required for self-hosting." >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  umask 077
  cp .env.selfhost.example .env
  chmod 600 .env
  echo "Created .env from .env.selfhost.example (permissions 600)."
else
  echo "Keeping existing .env (only updating explicitly requested options)."
fi

if [[ -n "${APP_PORT}" ]]; then
  set_env_val "APP_PORT" "${APP_PORT}"
fi

EFFECTIVE_PORT="$(get_env_val "APP_PORT")"
EFFECTIVE_PORT="${EFFECTIVE_PORT:-8000}"

if [[ "${TEAM_AUTH}" -eq 1 ]]; then
  set_env_val "AUTH_MODE" "required"
  if [[ -z "$(get_env_val "ADMIN_API_KEY")" ]]; then
    set_env_val "ADMIN_API_KEY" "$(gen_secret)"
    echo "Generated ADMIN_API_KEY inside .env (not printed)."
  fi
elif [[ -z "$(get_env_val "AUTH_MODE")" ]]; then
  set_env_val "AUTH_MODE" "optional"
fi

if [[ "${MODE}" == "full" ]] && [[ -z "$(get_env_val "POSTGRES_PASSWORD")" ]]; then
  set_env_val "POSTGRES_PASSWORD" "$(gen_secret)"
  echo "Generated POSTGRES_PASSWORD inside .env (not printed)."
fi

if [[ -n "${TLS_DOMAIN}" ]]; then
  set_env_val "DOMAIN" "${TLS_DOMAIN}"
fi

if [[ -n "${OLLAMA_MODEL}" ]]; then
  set_env_val "LLM_PROVIDER" "openai"
  set_env_val "LLM_API_KEY" "ollama"
  set_env_val "LLM_MODEL" "${OLLAMA_MODEL}"
  set_env_val "LLM_BASE_URL" "http://host.docker.internal:11434/v1"
  echo "Configured local Ollama endpoint for model: ${OLLAMA_MODEL}"
fi

echo "Starting self-hosted stack: docker compose ${COMPOSE_ARGS[*]} up -d --build"
docker compose "${COMPOSE_ARGS[@]}" up -d --build

echo "Waiting for local readiness at http://127.0.0.1:${EFFECTIVE_PORT}/ready ..."
for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${EFFECTIVE_PORT}/ready" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

echo ""
echo "Self-hosted check:"
curl -sf "http://127.0.0.1:${EFFECTIVE_PORT}/ready" || echo "(Still starting — check: docker compose ${COMPOSE_ARGS[*]} logs -f)"
echo ""
if [[ -n "${TLS_DOMAIN}" ]]; then
  echo "Self-hosted HTTPS URL: https://${TLS_DOMAIN}"
else
  echo "Self-hosted local URL: http://127.0.0.1:${EFFECTIVE_PORT}"
fi
echo "Hosted Azure URL:      ${HOSTED_URL} (unchanged)"
echo "Stop self-hosted:      docker compose ${COMPOSE_ARGS[*]} down"
