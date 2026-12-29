from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str


class NotebookCellIR(BaseModel):
    index: int
    cell_type: str
    source: str
    stripped_magics: list[str] = Field(default_factory=list)
    detected_paths: list[str] = Field(default_factory=list)


class NotebookIR(BaseModel):
    notebook_name: str
    nbformat_version: str
    cells: list[NotebookCellIR] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    detected_frameworks: list[str] = Field(default_factory=list)
    functions: list[str] = Field(default_factory=list)
    removed_magics: list[str] = Field(default_factory=list)
    hardcoded_paths: list[str] = Field(default_factory=list)
    data_dependencies: list[str] = Field(default_factory=list)
    gpu_assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    input_type: str = "notebook"
    model_artifact_path: str | None = None
    model_globals: list[str] = Field(default_factory=list)
    feature_names_hint: list[str] = Field(default_factory=list)


class DiffReport(BaseModel):
    job_id: str
    pipeline_mode: str = "mlops"
    removed_magics: list[str] = Field(default_factory=list)
    rewritten_paths: dict[str, str] = Field(default_factory=dict)
    inferred_dependencies: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    repair_attempts: int = 0
    debug_attempts: int = 0
    debug_history: list[dict[str, object]] = Field(default_factory=list)
    validation_passed: bool = False
    judge_approved: bool = False
    judge_score: float = 0.0
    judge_feedback: list[str] = Field(default_factory=list)
    judge_checks: list[dict[str, object]] = Field(default_factory=list)
    sandbox_executed: bool = False
    sandbox_passed: bool | None = None
    sandbox_output: str | None = None
    verifier_verdict: str | None = None
    verifier_first_divergence: str | None = None
    verifier_report_url: str | None = None


class UploadResponse(BaseModel):
    job_id: str
    status: str
    pipeline_mode: str = "mlops"
    generated_files: list[str] = Field(default_factory=list)
    diff_report: DiffReport | None = None
    message: str | None = None


class JobSummary(BaseModel):
    job_id: str
    notebook_name: str
    pipeline_mode: str = "mlops"
    status: str
    current_stage: str
    updated_at: str
    judge_score: float | None = None
    ci_status: str | None = None
    owner_id: str | None = None


class JobStatusResponse(BaseModel):
    job_id: str
    pipeline_mode: str = "mlops"
    status: str
    current_stage: str = "done"
    notebook_name: str | None = None
    error: str | None = None
    stage_logs: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    generated_files: list[str] = Field(default_factory=list)
    file_previews: dict[str, str] = Field(default_factory=dict)
    diff_report: DiffReport | None = None
    pr_url: str | None = None
    pr_number: int | None = None
    branch_name: str | None = None
    head_sha: str | None = None
    ci_status: str | None = None
    ci_summary: list[dict[str, str]] = Field(default_factory=list)
    ci_run_url: str | None = None
    ci_gate_active: bool = False
    target_repo: str | None = None


class GitHubConnectRequest(BaseModel):
    github_token: str
    github_repo: str
    github_base_branch: str = "main"


class GitHubConnectResponse(BaseModel):
    connected: bool
    repo: str
    base_branch: str
    login: str
    can_push: bool


class DeployRequest(BaseModel):
    confirm: bool = False
    branch_name: str | None = None
    pr_title: str | None = None
    gate_on_ci: bool = True
    auto_debug: bool = True
    auto_merge_deploy: bool = True
    sync_cloud_config: bool = False
    create_new_repo: bool = False
    new_repo_name: str | None = None
    new_repo_private: bool = True


class CIDebugResponse(BaseModel):
    job_id: str
    status: str
    debug_attempt: int
    max_debug_retries: int
    error_type: str
    patched_files: list[str] = Field(default_factory=list)
    head_sha: str | None = None
    message: str


class DeployResponse(BaseModel):
    job_id: str
    status: str
    branch_name: str | None = None
    pr_url: str | None = None
    pr_number: int | None = None
    head_sha: str | None = None
    ci_status: str | None = None
    target_repo: str | None = None
    message: str


class CIStatusResponse(BaseModel):
    job_id: str
    status: str
    ci_status: str
    pr_url: str | None = None
    pr_number: int | None = None
    branch_name: str | None = None
    ci_run_url: str | None = None
    summary: list[dict[str, str]] = Field(default_factory=list)


class CompleteJobRequest(BaseModel):
    confirm: bool = False
    merge_pr: bool = False


class AuthRegisterRequest(BaseModel):
    display_name: str


class AuthLoginRequest(BaseModel):
    api_key: str


class AuthSessionResponse(BaseModel):
    tenant_id: str
    display_name: str
    is_admin: bool
    role: str = "owner"
    scopes: list[str] = Field(default_factory=lambda: ["*"])
    api_key: str | None = None


class CreateScopedKeyRequest(BaseModel):
    display_name: str
    role: str = "developer"


class LLMConnectRequest(BaseModel):
    api_key: str
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "openai/gpt-oss-120b"
    provider: str = "openai-compatible"


class LLMConnectResponse(BaseModel):
    configured: bool
    provider: str
    model: str
    base_url: str
