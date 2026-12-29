import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
SAFE_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$")
ACR_NAME_RE = re.compile(r"^[a-z0-9]{5,50}$")
AWS_ROLE_ARN_RE = re.compile(r"^arn:aws(?:-[a-z]+)?:iam::\d{12}:role/[A-Za-z0-9_+=,.@/\-]+$")
AWS_APPRUNNER_ARN_RE = re.compile(r"^arn:aws(?:-[a-z]+)?:apprunner:[a-z0-9\-]+:\d{12}:service/[A-Za-z0-9._/\-]+$")
REGION_RE = re.compile(r"^[a-z]+(?:-[a-z0-9]+)+$|^[a-z]+[a-z0-9]+$")
GCP_PROJECT_RE = re.compile(r"^[a-z][a-z0-9\-]{4,29}$")
GCP_WIF_RE = re.compile(
    r"^projects/\d+/locations/global/workloadIdentityPools/[A-Za-z0-9\-]+/providers/[A-Za-z0-9\-]+$"
)
GCP_SA_EMAIL_RE = re.compile(r"^[a-z0-9\-]+@[a-z0-9\-]+\.iam\.gserviceaccount\.com$")

CLOUD_PROVIDERS = ("azure", "aws", "gcp")


def mask_identifier(value: str, keep: int = 4) -> str:
    clean = (value or "").strip()
    if not clean:
        return ""
    if len(clean) <= keep + 2:
        return "*" * len(clean)
    return f"***{clean[-keep:]}"


class AzureCloudLinkRequest(BaseModel):
    tenant_id: str
    subscription_id: str
    client_id: str
    acr_name: str
    container_app_name: str
    resource_group: str
    location: str = "centralindia"

    @field_validator("tenant_id", "subscription_id", "client_id")
    @classmethod
    def _check_uuid(cls, v: str) -> str:
        clean = v.strip()
        if not UUID_RE.match(clean):
            raise ValueError("Must be a valid UUID.")
        return clean

    @field_validator("acr_name")
    @classmethod
    def _check_acr(cls, v: str) -> str:
        clean = v.strip().lower()
        if not ACR_NAME_RE.match(clean):
            raise ValueError("ACR name must be 5-50 lowercase alphanumeric characters.")
        return clean

    @field_validator("container_app_name", "resource_group", "location")
    @classmethod
    def _check_safe(cls, v: str) -> str:
        clean = v.strip()
        if not SAFE_NAME_RE.match(clean):
            raise ValueError("Contains invalid characters.")
        return clean


class AWSCloudLinkRequest(BaseModel):
    role_arn: str
    region: str = "us-east-1"
    ecr_repository: str
    apprunner_service_arn: str = ""

    @field_validator("role_arn")
    @classmethod
    def _check_role(cls, v: str) -> str:
        clean = v.strip()
        if not AWS_ROLE_ARN_RE.match(clean):
            raise ValueError("Must be a valid IAM Role ARN (arn:aws:iam::<account>:role/<name>).")
        return clean

    @field_validator("region")
    @classmethod
    def _check_region(cls, v: str) -> str:
        clean = v.strip().lower()
        if not REGION_RE.match(clean):
            raise ValueError("Invalid AWS region.")
        return clean

    @field_validator("ecr_repository")
    @classmethod
    def _check_repo(cls, v: str) -> str:
        clean = v.strip()
        if not re.match(r"^[a-z0-9][a-z0-9._/\-]{0,120}$", clean) or ".." in clean:
            raise ValueError("Invalid ECR repository name.")
        return clean

    @field_validator("apprunner_service_arn")
    @classmethod
    def _check_apprunner(cls, v: str) -> str:
        clean = v.strip()
        if clean and not AWS_APPRUNNER_ARN_RE.match(clean):
            raise ValueError("Invalid App Runner service ARN.")
        return clean


class GCPCloudLinkRequest(BaseModel):
    project_id: str
    region: str = "us-central1"
    workload_identity_provider: str
    service_account_email: str
    artifact_registry_repo: str = "mlops-repo"
    cloud_run_service: str = "mlops-service"

    @field_validator("project_id")
    @classmethod
    def _check_proj(cls, v: str) -> str:
        clean = v.strip().lower()
        if not GCP_PROJECT_RE.match(clean):
            raise ValueError("Invalid GCP project ID.")
        return clean

    @field_validator("region")
    @classmethod
    def _check_region(cls, v: str) -> str:
        clean = v.strip().lower()
        if not REGION_RE.match(clean):
            raise ValueError("Invalid GCP region.")
        return clean

    @field_validator("workload_identity_provider")
    @classmethod
    def _check_wif(cls, v: str) -> str:
        clean = v.strip()
        if not GCP_WIF_RE.match(clean):
            raise ValueError(
                "Must match projects/<num>/locations/global/workloadIdentityPools/<pool>/providers/<provider>."
            )
        return clean

    @field_validator("service_account_email")
    @classmethod
    def _check_sa(cls, v: str) -> str:
        clean = v.strip().lower()
        if not GCP_SA_EMAIL_RE.match(clean):
            raise ValueError("Must be a valid *.iam.gserviceaccount.com email.")
        return clean

    @field_validator("artifact_registry_repo", "cloud_run_service")
    @classmethod
    def _check_name(cls, v: str) -> str:
        clean = v.strip().lower()
        if not SAFE_NAME_RE.match(clean):
            raise ValueError("Contains invalid characters.")
        return clean


def build_github_actions_payload(provider: str, cfg: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Map a linked cloud OIDC config to (github_secrets, github_variables)."""
    p = provider.lower()
    if p == "azure":
        return (
            {
                "AZURE_TENANT_ID": str(cfg["tenant_id"]),
                "AZURE_SUBSCRIPTION_ID": str(cfg["subscription_id"]),
                "AZURE_CLIENT_ID": str(cfg["client_id"]),
            },
            {
                "AZURE_ACR_NAME": str(cfg["acr_name"]),
                "AZURE_CONTAINER_APP": str(cfg["container_app_name"]),
                "AZURE_RESOURCE_GROUP": str(cfg["resource_group"]),
            },
        )
    if p == "aws":
        vars_map = {
            "AWS_REGION": str(cfg["region"]),
            "AWS_ECR_REPOSITORY": str(cfg["ecr_repository"]),
        }
        if cfg.get("apprunner_service_arn"):
            vars_map["AWS_APPRUNNER_SERVICE_ARN"] = str(cfg["apprunner_service_arn"])
        return ({"AWS_ROLE_ARN": str(cfg["role_arn"])}, vars_map)
    if p == "gcp":
        return (
            {
                "GCP_WORKLOAD_IDENTITY_PROVIDER": str(cfg["workload_identity_provider"]),
                "GCP_SERVICE_ACCOUNT": str(cfg["service_account_email"]),
            },
            {
                "GCP_PROJECT_ID": str(cfg["project_id"]),
                "GCP_REGION": str(cfg["region"]),
                "GCP_ARTIFACT_REGISTRY_REPO": str(cfg["artifact_registry_repo"]),
                "GCP_CLOUD_RUN_SERVICE": str(cfg["cloud_run_service"]),
            },
        )
    raise ValueError(f"Unsupported cloud provider: {provider!r}")


def summarize_cloud_config(provider: str, cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Return a safe, masked UI summary (never exposes raw OIDC IDs/ARNs)."""
    if not cfg:
        return {"provider": provider, "connected": False, "auth_type": "oidc", "details": {}}
    if provider == "azure":
        return {
            "provider": "azure",
            "connected": True,
            "auth_type": "oidc",
            "details": {
                "acr_name": cfg.get("acr_name", ""),
                "container_app_name": cfg.get("container_app_name", ""),
                "resource_group": cfg.get("resource_group", ""),
                "location": cfg.get("location", "centralindia"),
                "client_id_masked": mask_identifier(str(cfg.get("client_id", ""))),
                "subscription_masked": mask_identifier(str(cfg.get("subscription_id", ""))),
            },
        }
    if provider == "aws":
        return {
            "provider": "aws",
            "connected": True,
            "auth_type": "oidc",
            "details": {
                "region": cfg.get("region", ""),
                "ecr_repository": cfg.get("ecr_repository", ""),
                "has_apprunner_arn": bool(cfg.get("apprunner_service_arn")),
                "role_arn_masked": mask_identifier(str(cfg.get("role_arn", "")), keep=8),
            },
        }
    if provider == "gcp":
        return {
            "provider": "gcp",
            "connected": True,
            "auth_type": "oidc",
            "details": {
                "project_id": cfg.get("project_id", ""),
                "region": cfg.get("region", ""),
                "artifact_registry_repo": cfg.get("artifact_registry_repo", ""),
                "cloud_run_service": cfg.get("cloud_run_service", ""),
                "service_account_masked": mask_identifier(str(cfg.get("service_account_email", "")), keep=10),
            },
        }
    return {"provider": provider, "connected": False, "auth_type": "oidc", "details": {}}
