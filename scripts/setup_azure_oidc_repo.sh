#!/usr/bin/env bash
set -euo pipefail

# Configure Azure Entra ID OIDC federated credentials + GitHub Actions secrets/vars
# for a brand-new generated repository. Automatically avoids Azure's 20-credential
# limit per app registration by warning or creating a dedicated app when needed.
#
# Usage:
#   ./scripts/setup_azure_oidc_repo.sh <owner/repo> <container_app_name> [resource_group] [acr_name] [app_client_id]

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <owner/repo> <container_app_name> [resource_group] [acr_name] [app_client_id]" >&2
  exit 1
fi

REPO="$1"
APP_NAME="$2"
RG="${3:-my-ml-rg}"
ACR="${4:-mymlregistry2026}"
APP_ID="${5:-}"

if [[ ! "$REPO" =~ ^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$ ]]; then
  echo "Invalid repository format: $REPO (expected owner/repo)" >&2
  exit 1
fi

SUB_ID="$(az account show --query id -o tsv)"
TENANT_ID="$(az account show --query tenantId -o tsv)"
OWNER_LOGIN="${REPO%/*}"
REPO_NAME="${REPO#*/}"
REPO_ID="$(gh api "repos/${REPO}" --jq '.id')"
OWNER_ID="$(gh api "repos/${REPO}" --jq '.owner.id')"

if [[ -z "$APP_ID" ]]; then
  CANDIDATE="$(az ad app list --display-name "mlops-generated-service-oidc" --query '[0].appId' -o tsv || true)"
  if [[ -n "$CANDIDATE" ]]; then
    CRED_COUNT="$(az ad app federated-credential list --id "$CANDIDATE" --query 'length(@)' -o tsv)"
    if (( CRED_COUNT + 4 <= 20 )); then
      APP_ID="$CANDIDATE"
    fi
  fi
fi

if [[ -z "$APP_ID" ]]; then
  DISPLAY="oidc-${REPO_NAME}"
  echo "Creating dedicated Entra ID app registration: $DISPLAY"
  APP_ID="$(az ad app create --display-name "$DISPLAY" --query appId -o tsv)"
  az ad sp create --id "$APP_ID" >/dev/null
  SP_OBJ="$(az ad sp show --id "$APP_ID" --query id -o tsv)"
  az role assignment create --assignee-object-id "$SP_OBJ" --assignee-principal-type ServicePrincipal \
    --role "Contributor" --scope "/subscriptions/${SUB_ID}/resourceGroups/${RG}" >/dev/null
  ACR_ID="$(az acr show --name "$ACR" --resource-group "$RG" --query id -o tsv)"
  az role assignment create --assignee-object-id "$SP_OBJ" --assignee-principal-type ServicePrincipal \
    --role "AcrPush" --scope "$ACR_ID" >/dev/null
fi

SLUG="$(echo "$REPO_NAME" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9-')"
add_cred() {
  local name="$1"
  local subject="$2"
  if az ad app federated-credential list --id "$APP_ID" --query "[?name=='${name}'].name" -o tsv | grep -q .; then
    echo "Federated credential '$name' already exists — skipping."
    return
  fi
  az ad app federated-credential create --id "$APP_ID" --parameters "{
    \"name\": \"${name}\",
    \"issuer\": \"https://token.actions.githubusercontent.com\",
    \"subject\": \"${subject}\",
    \"description\": \"GitHub Actions OIDC for ${REPO}\",
    \"audiences\": [\"api://AzureADTokenExchange\"]
  }" >/dev/null
  echo "Added federated credential: $name"
}

# Support both immutable ID-based and name-based GitHub Actions OIDC subjects
add_cred "gh-${SLUG}-main"      "repo:${OWNER_LOGIN}@${OWNER_ID}/${REPO_NAME}@${REPO_ID}:ref:refs/heads/main"
add_cred "gh-${SLUG}-prod"      "repo:${OWNER_LOGIN}@${OWNER_ID}/${REPO_NAME}@${REPO_ID}:environment:production"
add_cred "gh-${SLUG}-main-name" "repo:${REPO}:ref:refs/heads/main"
add_cred "gh-${SLUG}-prod-name" "repo:${REPO}:environment:production"

# Enable Actions write permission so publish-ghcr succeeds
gh api -X PUT "repos/${REPO}/actions/permissions/workflow" \
  -f default_workflow_permissions=write -F can_approve_pull_request_reviews=false >/dev/null

# Sync non-static OIDC identifiers and target variables
gh secret set AZURE_CLIENT_ID -R "$REPO" --body "$APP_ID"
gh secret set AZURE_TENANT_ID -R "$REPO" --body "$TENANT_ID"
gh secret set AZURE_SUBSCRIPTION_ID -R "$REPO" --body "$SUB_ID"
gh variable set AZURE_ACR_NAME -R "$REPO" --body "$ACR"
gh variable set AZURE_RESOURCE_GROUP -R "$REPO" --body "$RG"
gh variable set AZURE_CONTAINER_APP -R "$REPO" --body "$APP_NAME"

echo "Done! ${REPO} is configured for Azure OIDC deployment to ${APP_NAME} (rg=${RG}, acr=${ACR})."
