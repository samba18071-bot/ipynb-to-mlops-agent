import json
from dataclasses import dataclass, field
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from app.schemas import NotebookIR
from src.agent.judge import judge_generated_project
from src.agent.learnings import load_learnings_rules
from src.agent.llm_client import LLMClient
from src.agent.validator import is_safe_relative_path, validate_generated_project
from src.ingestion.analyzer import map_frameworks_and_pins

TEMPLATES_DIR = Path(__file__).resolve().parent.parent / "templates"

ALLOWED_LLM_TOP_DIRS = {"src", "app", "tests"}
PROTECTED_INFRA_KEYS = {
    "Dockerfile",
    ".dockerignore",
    ".dvcignore",
    "dvc.yaml",
    ".github/workflows/ci.yml",
    ".github/workflows/ci-cd.yml",
    "requirements.txt",
    "src/mlflow_utils.py",
    "src/monitoring.py",
    "monitoring/prometheus.yml",
    "monitoring/alerts.yml",
}

SYSTEM_PROMPT = """You are a senior MLOps and Backend Systems Engineer.
Convert the provided NotebookIR JSON into a clean, modular, production-ready Python 3.11+ project.
Return ONLY a valid JSON object mapping relative file paths to their full file contents.
Required keys:
- "src/data.py": data loading and preprocessing functions. If the notebook uses sklearn built-in or synthetic data (load_iris, load_digits, make_classification, make_regression, generated arrays), src/data.py MUST create or load that same data in code and NEVER require an external CSV file. Use a configurable DATA_PATH env var only when the notebook actually reads a CSV.
- "src/train.py": training with MLflow experiment tracking (using src.mlflow_utils), parameter/metric logging, and model export. For sklearn notebooks use an sklearn Pipeline and log_training_summary(params=..., metrics=..., model=pipeline). For notebooks whose primary framework is torch (deep learning), src/train.py MUST keep a PyTorch nn.Module and training loop, call start_mlflow_run(experiment_name='...') and log_training_summary(params=..., metrics=...) WITHOUT model=, and save the model with torch.save(model.state_dict(), 'models/model.pt'). NEVER replace a torch model with a scikit-learn estimator.
- "src/predict.py": inference wrapper with explicit Pydantic BaseModel input/output schemas and Field constraints. For torch notebooks, rebuild the same nn.Module architecture, import torch lazily INSIDE functions (never at module import time), and load models/model.pt.
- "app/main.py": FastAPI serving app using lifespan model loading, GET /health, and POST /predict. In predict handler, load model via getattr(app.state, 'model', None) (never via Depends(get_model) or app.state.model direct access). If model is None, attempt lazy load inside the handler; on FileNotFoundError raise HTTPException(503). This ensures empty/invalid request bodies return 422 before any model access.
- "tests/test_smoke.py": pytest unit and FastAPI TestClient smoke tests (including 422 validation test). Do not call the real prediction path with a valid payload when the model may be missing.

Rules:
- Never include IPython magics (!pip, %matplotlib), Colab calls, eval/exec, os.system, or hardcoded secrets.
- Never load model artifacts (joblib.load, pickle.load, torch.load) at module import time; load lazily inside functions or inside FastAPI lifespan only if the file exists.
- Use Pydantic v2 only: @field_validator / @model_validator (never @validator or @root_validator), and Field/conlist/constr arguments min_length/max_length/pattern (never min_items/max_items/regex).
- Parse dates with pd.to_datetime(...) instead of .str.split("/").
- Fit StandardScaler/preprocessors inside sklearn Pipeline AFTER train_test_split (never before splitting).
- In src/train.py, import start_mlflow_run and log_training_summary from src.mlflow_utils. Use exactly this pattern: "with start_mlflow_run(experiment_name='...') as run:" followed by "log_training_summary(params={...}, metrics={...}, model=clf)". Do NOT pass "run" positionally or an "artifacts" argument to log_training_summary. src.mlflow_utils ONLY exports start_mlflow_run and log_training_summary (never import load_model from src.mlflow_utils). Never pass deprecated use_label_encoder to XGBClassifier.
- In tests/test_smoke.py, do not assume models/model.pkl exists at test time (test GET /health and POST /predict 422 validation).
- Rewrite hardcoded local/Colab paths to configurable environment variables or relative paths under data/.
- Do NOT return Dockerfile, .github/workflows/ci-cd.yml, requirements.txt, or src/mlflow_utils.py (these are rendered deterministically).
- Keep code modular, typed, and CPU-compatible."""


@dataclass
class RefactorResult:
    files: dict[str, str]
    rewritten_paths: dict[str, str]
    inferred_dependencies: list[str]
    repair_attempts: int
    validation_passed: bool
    judge_approved: bool = False
    judge_score: float = 0.0
    judge_feedback: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def render_template_files(
    ir: NotebookIR,
    app_name: str,
    deploy_targets: list[str] | tuple[str, ...] = ("azure",),
) -> tuple[dict[str, str], list[str]]:
    """Render deterministic infrastructure, security, and MLOps template files."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(["html", "htm", "xml"]),
    )

    _, pins = map_frameworks_and_pins(ir.imports)
    req_lines = sorted(set(pins + ["pytest==8.3.4", "httpx==0.28.0"]))

    dockerfile_tpl = env.get_template("dockerfile.j2")
    ci_tpl = env.get_template("github_ci.yml.j2")
    cicd_tpl = env.get_template("github_cicd.yml.j2")
    dvc_tpl = env.get_template("dvc.yaml.j2")
    prom_tpl = env.get_template("prometheus.yml.j2")
    alerts_tpl = env.get_template("alerts.yml.j2")
    mlflow_utils_content = (TEMPLATES_DIR / "mlflow_utils.py").read_text(encoding="utf-8")
    ml_monitoring_content = (TEMPLATES_DIR / "ml_monitoring.py").read_text(encoding="utf-8")

    dockerignore = (
        ".env\n"
        ".env.*\n"
        ".git\n"
        ".venv\n"
        "__pycache__\n"
        ".pytest_cache\n"
        "mlruns\n"
        "mlflow.db\n"
        "*.ipynb\n"
    )
    dvcignore = "__pycache__\n*.pyc\n.pytest_cache\n"

    normalized_targets = list(deploy_targets) or ["azure"]
    files = {
        "requirements.txt": "\n".join(req_lines) + "\n",
        "Dockerfile": dockerfile_tpl.render(app_name=app_name, port=8000),
        ".dockerignore": dockerignore,
        ".dvcignore": dvcignore,
        "dvc.yaml": dvc_tpl.render(app_name=app_name),
        ".github/workflows/ci.yml": ci_tpl.render(),
        ".github/workflows/ci-cd.yml": cicd_tpl.render(
            app_name=app_name,
            deploy_targets=normalized_targets,
        ),
        "src/mlflow_utils.py": mlflow_utils_content,
        "src/monitoring.py": ml_monitoring_content,
        "monitoring/prometheus.yml": prom_tpl.render(app_name=app_name),
        "monitoring/alerts.yml": alerts_tpl.render(app_name=app_name, mode="mlops"),
        "src/__init__.py": "",
        "app/__init__.py": "",
        "tests/__init__.py": "",
    }
    return files, req_lines


def build_rewritten_paths(ir: NotebookIR) -> dict[str, str]:
    """Map detected hardcoded paths to clean container-relative data paths."""
    rewritten: dict[str, str] = {}
    for raw_path in ir.hardcoded_paths:
        normalized = raw_path.replace("\\", "/")
        filename = Path(normalized).name or "dataset.csv"
        rewritten[raw_path] = f"data/{filename}"
    return rewritten


def filter_safe_llm_files(raw_files: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """Keep only safe Python source files under src/, app/, or tests/; never overwrite infra templates."""
    safe: dict[str, str] = {}
    rejected: list[str] = []

    for rel_path, content in raw_files.items():
        if rel_path in PROTECTED_INFRA_KEYS:
            rejected.append(f"Ignored LLM override of protected template: {rel_path}")
            continue
        if not is_safe_relative_path(rel_path):
            rejected.append(f"Rejected unsafe LLM file path: {rel_path}")
            continue
        top_dir = rel_path.split("/", 1)[0]
        if top_dir not in ALLOWED_LLM_TOP_DIRS or not rel_path.endswith(".py"):
            rejected.append(f"Ignored unexpected non-module LLM path: {rel_path}")
            continue
        safe[rel_path] = content

    return safe, rejected


def merge_project_files(
    infra_files: dict[str, str],
    previous_py: dict[str, str],
    new_py: dict[str, str],
) -> dict[str, str]:
    """Merge partial LLM repair patches while guaranteeing deterministic infra templates always win."""
    merged_py = {**previous_py, **new_py}
    return {**merged_py, **infra_files}


def build_repair_prompt(issues: list[str], current_files: dict[str, str]) -> str:
    """Format validation and judge issues into a compact, targeted repair prompt."""
    editable_py = {
        k: v
        for k, v in current_files.items()
        if k.endswith(".py") and k not in PROTECTED_INFRA_KEYS
    }
    joined_issues = "\n".join(issues)
    targeted = {k: v for k, v in editable_py.items() if k in joined_issues}
    selected = targeted or editable_py
    syntax_hint = (
        "\n- When a file has a SyntaxError, rewrite that entire Python file cleanly from scratch (do not preserve malformed lines)."
        if any("SyntaxError" in issue for issue in issues)
        else ""
    )
    return (
        "Fix the following validation/judge issues in the generated Python files:\n"
        + "\n".join(f"- {issue}" for issue in issues)
        + syntax_hint
        + "\n\nAffected Python files JSON:\n"
        + json.dumps(selected, separators=(",", ":"))
        + "\n\nReturn a JSON object containing ONLY the corrected Python files."
    )


def refactor_notebook(
    ir: NotebookIR,
    llm_client: LLMClient,
    max_repair_retries: int = 3,
    app_name: str = "mlops-service",
    deploy_targets: list[str] | tuple[str, ...] = ("azure",),
) -> RefactorResult:
    """Refactor NotebookIR into a modular MLOps repository with bounded AST/lint/judge repair."""
    user_prompt = (
        "Refactor the following NotebookIR into the required Python modules.\n\n"
        f"{ir.model_dump_json(indent=2)}"
    )

    infra_files, inferred_deps = render_template_files(
        ir, app_name=app_name, deploy_targets=deploy_targets
    )
    sys_prompt = SYSTEM_PROMPT + load_learnings_rules()
    raw_py = llm_client.generate_json(sys_prompt, user_prompt)
    generated_py, rejected_msgs = filter_safe_llm_files(raw_py)
    combined_files = merge_project_files(infra_files, {}, generated_py)

    errors = validate_generated_project(combined_files)
    verdict = judge_generated_project(ir, combined_files) if not errors else None
    repair_attempts = 0
    warnings = list(ir.warnings) + rejected_msgs

    while repair_attempts < max_repair_retries and (
        errors or (verdict is not None and not verdict.approved)
    ):
        repair_attempts += 1
        issues = list(errors)
        if verdict is not None and not verdict.approved:
            issues.extend(f"Judge feedback: {item}" for item in verdict.feedback)

        repaired_raw = llm_client.generate_json(
            SYSTEM_PROMPT, build_repair_prompt(issues, combined_files)
        )
        repaired_py, rej = filter_safe_llm_files(repaired_raw)
        warnings.extend(rej)
        generated_py = {**generated_py, **repaired_py}
        combined_files = merge_project_files(infra_files, generated_py, {})

        errors = validate_generated_project(combined_files)
        verdict = judge_generated_project(ir, combined_files) if not errors else None

    if verdict is None:
        verdict = judge_generated_project(ir, combined_files)
    if errors:
        warnings.extend(f"Validation error after {repair_attempts} repair(s): {e}" for e in errors)
    if not verdict.approved:
        warnings.extend(f"Judge concern: {item}" for item in verdict.feedback)

    return RefactorResult(
        files=combined_files,
        rewritten_paths=build_rewritten_paths(ir),
        inferred_dependencies=inferred_deps,
        repair_attempts=repair_attempts,
        validation_passed=len(errors) == 0,
        judge_approved=verdict.approved,
        judge_score=verdict.score,
        judge_feedback=verdict.feedback,
        warnings=warnings,
    )
