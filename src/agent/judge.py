import ast
import re
from dataclasses import dataclass, field

import yaml

from app.schemas import NotebookIR

REQUIRED_ALL_FILES = (
    "src/data.py",
    "src/train.py",
    "src/predict.py",
    "src/mlflow_utils.py",
    "app/main.py",
    "tests/test_smoke.py",
    "requirements.txt",
    "Dockerfile",
    ".github/workflows/ci-cd.yml",
)

NON_ROOT_USER_RE = re.compile(r"^\s*USER\s+(\S+)", re.MULTILINE)
FROM_RE = re.compile(r"^\s*FROM\s+", re.MULTILINE | re.IGNORECASE)


@dataclass
class JudgeVerdict:
    approved: bool
    score: float
    feedback: list[str] = field(default_factory=list)
    checks: list[dict[str, object]] = field(default_factory=list)


def _safe_parse(code: str) -> ast.AST | None:
    try:
        return ast.parse(code)
    except SyntaxError:
        return None


def _has_route(tree: ast.AST | None, method: str, target_path: str) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == method
                    and dec.args
                    and isinstance(dec.args[0], ast.Constant)
                    and dec.args[0].value == target_path
                ):
                    return True
    return False


def _imports_mlflow(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == "mlflow" or a.name.startswith("mlflow.") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if (
                node.module == "mlflow"
                or node.module.startswith("mlflow.")
                or node.module.endswith("mlflow_utils")
            ):
                return True
    return False


def _has_pydantic_model(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if isinstance(base, ast.Name) and base.id == "BaseModel":
                    return True
                if isinstance(base, ast.Attribute) and base.attr == "BaseModel":
                    return True
    return False


def _has_test_function(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test_")
        for node in ast.walk(tree)
    )


def _find_leaked_paths(ir: NotebookIR, files: dict[str, str]) -> list[str]:
    if not ir.hardcoded_paths:
        return []
    leaked: set[str] = set()
    for path, content in files.items():
        if not path.endswith(".py"):
            continue
        tree = _safe_parse(content)
        if tree is None:
            for raw_path in ir.hardcoded_paths:
                if raw_path in content:
                    leaked.add(raw_path)
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for raw_path in ir.hardcoded_paths:
                    if raw_path in node.value:
                        leaked.add(raw_path)
    return sorted(leaked)


def _check_cicd_yaml(cicd_text: str) -> str | None:
    try:
        doc = yaml.safe_load(cicd_text)
    except yaml.YAMLError as exc:
        return f".github/workflows/ci-cd.yml is invalid YAML: {exc}"
    if not isinstance(doc, dict):
        return ".github/workflows/ci-cd.yml must be a YAML mapping."

    jobs = doc.get("jobs")
    if not isinstance(jobs, dict):
        return ".github/workflows/ci-cd.yml must define a 'jobs' mapping."

    has_static_creds = (
        "AZURE_CREDENTIALS" in cicd_text
        or "AWS_SECRET_ACCESS_KEY" in cicd_text
        or "GCP_SA_KEY" in cicd_text
    )
    has_azure_login = False
    has_aws_oidc = False
    has_gcp_oidc = False
    has_ghcr_publish = False
    for job in jobs.values():
        if not isinstance(job, dict):
            continue
        steps = job.get("steps")
        if not isinstance(steps, list):
            continue
        for step in steps:
            if not isinstance(step, dict):
                continue
            uses = str(step.get("uses", "")).strip()
            step_with = step.get("with")
            if uses == "azure/login@v2":
                has_azure_login = True
                if isinstance(step_with, dict) and "creds" in step_with:
                    has_static_creds = True
            elif uses.startswith("aws-actions/configure-aws-credentials@"):
                if isinstance(step_with, dict) and "role-to-assume" in step_with:
                    has_aws_oidc = True
                elif isinstance(step_with, dict) and "aws-access-key-id" in step_with:
                    has_static_creds = True
            elif uses.startswith("google-github-actions/auth@"):
                if isinstance(step_with, dict) and "workload_identity_provider" in step_with:
                    has_gcp_oidc = True
                elif isinstance(step_with, dict) and "credentials_json" in step_with:
                    has_static_creds = True
            elif uses.startswith("docker/login-action@"):
                if isinstance(step_with, dict) and step_with.get("registry") == "ghcr.io":
                    has_ghcr_publish = True

    if has_static_creds:
        return ".github/workflows/ci-cd.yml must use OIDC federated credentials, not static AZURE_CREDENTIALS, AWS_SECRET_ACCESS_KEY, or GCP credentials_json."

    top_perms = doc.get("permissions") or {}
    has_oidc_perm = (
        isinstance(top_perms, dict) and top_perms.get("id-token") == "write"
    ) or any(
        isinstance(job, dict)
        and isinstance(job.get("permissions"), dict)
        and job["permissions"].get("id-token") == "write"
        for job in jobs.values()
    )
    has_prod_env = any(
        isinstance(job, dict) and job.get("environment") == "production"
        for job in jobs.values()
    )
    valid_azure = has_oidc_perm and has_azure_login and has_prod_env
    valid_aws = has_oidc_perm and has_aws_oidc and has_prod_env
    valid_gcp = has_oidc_perm and has_gcp_oidc and has_prod_env
    if not (valid_azure or valid_aws or valid_gcp or has_ghcr_publish):
        return (
            ".github/workflows/ci-cd.yml must configure Azure OIDC (azure/login@v2), "
            "AWS OIDC (role-to-assume), GCP Workload Identity OIDC (workload_identity_provider), "
            "or GHCR publishing with a manual approval gate (environment: production)."
        )
    return None


def _check_dockerfile(dockerfile: str) -> str | None:
    if len(FROM_RE.findall(dockerfile)) < 2:
        return "Dockerfile must use a multi-stage build (at least 2 FROM stages)."
    users = NON_ROOT_USER_RE.findall(dockerfile)
    if not users:
        return "Dockerfile must set a non-root USER instruction."
    final_user = users[-1].strip().lower()
    if final_user in {"root", "0"} or final_user.startswith("0:"):
        return "Dockerfile final USER must be non-root (cannot be root or 0)."
    return None


def _find_import_time_model_loads(tree: ast.AST | None) -> list[str]:
    """Detect top-level joblib/pickle/torch load calls executed at import time (skipping defs/classes)."""
    if not isinstance(tree, ast.Module):
        return []
    hits: list[str] = []

    def _visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "load" and isinstance(node.func.value, ast.Name):
                if node.func.value.id in {"joblib", "pickle", "torch"}:
                    hits.append(f"{node.func.value.id}.load() at line {node.lineno}")
        for child in ast.iter_child_nodes(node):
            _visit(child)

    for stmt in tree.body:
        _visit(stmt)
    return hits


def _has_pydantic_v1_validator(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call):
                    if isinstance(dec.func, ast.Name) and dec.func.id == "validator":
                        return True
                    if isinstance(dec.func, ast.Attribute) and dec.func.attr == "validator":
                        return True
    return False


def _has_deprecated_xgb_arg(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "use_label_encoder":
                    return True
    return False


def _has_deprecated_on_event(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                if (
                    isinstance(dec, ast.Call)
                    and isinstance(dec.func, ast.Attribute)
                    and dec.func.attr == "on_event"
                ):
                    return True
    return False


def _has_fit_transform_before_split(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    scopes: list[list[ast.stmt]] = []
    if isinstance(tree, ast.Module):
        scopes.append(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            scopes.append(node.body)

    for body in scopes:
        fit_transform_lines: list[int] = []
        split_lines: list[int] = []
        for stmt in body:
            for node in ast.walk(stmt):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "fit_transform":
                        fit_transform_lines.append(node.lineno)
                    elif (
                        isinstance(node.func, ast.Name) and node.func.id == "train_test_split"
                    ) or (
                        isinstance(node.func, ast.Attribute) and node.func.attr == "train_test_split"
                    ):
                        split_lines.append(node.lineno)
        if fit_transform_lines and split_lines and min(fit_transform_lines) < min(split_lines):
            return True
    return False


def _has_fragile_date_split(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "split"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "str"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value in {"/", "\\"}
        ):
            return True
    return False


def judge_generated_project(ir: NotebookIR, files: dict[str, str]) -> JudgeVerdict:
    """Validate completeness, MLOps wiring, and security boundaries before packaging."""
    feedback: list[str] = []
    checks: list[dict[str, object]] = []
    checks_total = 14
    checks_passed = 0

    def _record(cid: int, name: str, ok: bool, detail: str = "") -> None:
        nonlocal checks_passed
        if ok:
            checks_passed += 1
        checks.append({"id": cid, "name": name, "passed": ok, "detail": detail})

    # 1. All required files present and non-empty
    missing = [
        p for p in REQUIRED_ALL_FILES if p not in files or not files[p].strip()
    ]
    if missing:
        msg = f"Missing or empty required artifacts: {', '.join(missing)}"
        feedback.append(msg)
        _record(1, "Required Artifacts", False, msg)
    else:
        _record(1, "Required Artifacts", True, "All 9 core files present")

    # 2. FastAPI serving endpoints present (via AST)
    app_tree = _safe_parse(files.get("app/main.py", ""))
    if _has_route(app_tree, "get", "/health") and _has_route(app_tree, "post", "/predict"):
        _record(2, "FastAPI Routes", True, "GET /health and POST /predict found")
    else:
        msg = "app/main.py must expose GET /health and POST /predict routes."
        feedback.append(msg)
        _record(2, "FastAPI Routes", False, msg)

    # 3. MLflow experiment tracking imported in training (via AST)
    train_tree = _safe_parse(files.get("src/train.py", ""))
    if _imports_mlflow(train_tree):
        _record(3, "MLflow Tracking", True, "MLflow imported in src/train.py")
    else:
        msg = "src/train.py must import and use MLflow experiment tracking."
        feedback.append(msg)
        _record(3, "MLflow Tracking", False, msg)

    # 4. Explicit Pydantic schemas in predict.py (via AST)
    predict_tree = _safe_parse(files.get("src/predict.py", ""))
    if _has_pydantic_model(predict_tree):
        _record(4, "Pydantic Schemas", True, "BaseModel schema defined")
    else:
        msg = "src/predict.py must define explicit Pydantic BaseModel schemas."
        feedback.append(msg)
        _record(4, "Pydantic Schemas", False, msg)

    # 5. Hardcoded notebook paths removed from generated Python code (via AST)
    leaked_paths = _find_leaked_paths(ir, files)
    if leaked_paths:
        msg = f"Hardcoded notebook paths still present in generated Python files: {', '.join(leaked_paths)}"
        feedback.append(msg)
        _record(5, "No Hardcoded Paths", False, msg)
    else:
        _record(5, "No Hardcoded Paths", True, "Zero leaked local/Colab paths")

    # 6. Multi-stage non-root Docker runtime
    docker_err = _check_dockerfile(files.get("Dockerfile", ""))
    if docker_err:
        feedback.append(docker_err)
        _record(6, "Hardened Dockerfile", False, docker_err)
    else:
        _record(6, "Hardened Dockerfile", True, "Multi-stage non-root runtime")

    # 7. Valid GitHub Actions YAML with OIDC + production approval gate
    cicd_err = _check_cicd_yaml(files.get(".github/workflows/ci-cd.yml", ""))
    if cicd_err:
        feedback.append(cicd_err)
        _record(7, "OIDC CI/CD YAML", False, cicd_err)
    else:
        _record(7, "OIDC CI/CD YAML", True, "Valid YAML with OIDC / GHCR gate")

    # 8. Smoke test file contains at least one pytest test function
    test_tree = _safe_parse(files.get("tests/test_smoke.py", ""))
    if _has_test_function(test_tree):
        _record(8, "Smoke Tests", True, "pytest test_* functions present")
    else:
        msg = "tests/test_smoke.py must define at least one test_* function."
        feedback.append(msg)
        _record(8, "Smoke Tests", False, msg)

    # 9. requirements.txt covers serving stack and detected frameworks (parsed package names)
    installed_pkgs: set[str] = set()
    for raw_line in files.get("requirements.txt", "").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        pkg_name = re.split(r"[<>=!~;\[\s]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        if pkg_name:
            installed_pkgs.add(pkg_name)
    expected_pkgs = {"fastapi", "uvicorn", "pydantic", "mlflow", *ir.detected_frameworks}
    missing_pkgs = sorted(
        pkg for pkg in expected_pkgs if pkg.lower().replace("_", "-") not in installed_pkgs
    )
    if missing_pkgs:
        msg = f"requirements.txt missing packages: {', '.join(missing_pkgs)}"
        feedback.append(msg)
        _record(9, "Dependencies Pinned", False, msg)
    else:
        _record(9, "Dependencies Pinned", True, "Core & ML packages declared")

    # 10. No import-time model loading in predict.py or app/main.py
    import_loads = [
        f"src/predict.py: {h}" for h in _find_import_time_model_loads(predict_tree)
    ] + [
        f"app/main.py: {h}" for h in _find_import_time_model_loads(app_tree)
    ]
    if import_loads:
        msg = (
            "Model artifacts must not be loaded at module import time (use FastAPI lifespan or lazy helper): "
            + ", ".join(import_loads)
        )
        feedback.append(msg)
        _record(10, "Lazy Model Load", False, msg)
    else:
        _record(10, "Lazy Model Load", True, "No top-level model deserialization")

    # 11. Pydantic v2 validators and modern XGBoost arguments
    modern_issues: list[str] = []
    if _has_pydantic_v1_validator(predict_tree):
        modern_issues.append("src/predict.py uses deprecated Pydantic v1 @validator (use @field_validator)")
    if _has_deprecated_xgb_arg(train_tree):
        modern_issues.append("src/train.py passes deprecated use_label_encoder to XGBClassifier")
    if modern_issues:
        feedback.extend(modern_issues)
        _record(11, "Modern ML/Pydantic APIs", False, "; ".join(modern_issues))
    else:
        _record(11, "Modern ML/Pydantic APIs", True, "v2 validators & modern kwargs")

    # 12. Modern FastAPI lifespan instead of deprecated @app.on_event
    if _has_deprecated_on_event(app_tree):
        msg = "app/main.py uses deprecated @app.on_event (use FastAPI lifespan)."
        feedback.append(msg)
        _record(12, "FastAPI Lifespan", False, msg)
    else:
        _record(12, "FastAPI Lifespan", True, "No deprecated @app.on_event")

    # 13. No fit_transform() data leakage before train_test_split()
    data_tree = _safe_parse(files.get("src/data.py", ""))
    if _has_fit_transform_before_split(train_tree) or _has_fit_transform_before_split(data_tree):
        msg = "Avoid calling .fit_transform() before train_test_split(); fit scalers inside a Pipeline after splitting."
        feedback.append(msg)
        _record(13, "Leakage Prevention", False, msg)
    else:
        _record(13, "Leakage Prevention", True, "No pre-split fit_transform()")

    # 14. Robust date parsing (avoid fragile .str.split('/'))
    if _has_fragile_date_split(data_tree) or _has_fragile_date_split(train_tree):
        msg = "Avoid fragile .str.split('/') date parsing; use pd.to_datetime() to support ISO and slash formats."
        feedback.append(msg)
        _record(14, "Date Parsing Safety", False, msg)
    else:
        _record(14, "Date Parsing Safety", True, "Robust datetime handling")

    score = round(checks_passed / checks_total, 2)
    approved = len(feedback) == 0
    return JudgeVerdict(approved=approved, score=score, feedback=feedback, checks=checks)
