import ast
import re

import yaml

from app.schemas import NotebookIR
from src.agent.judge import (
    JudgeVerdict,
    _check_dockerfile,
    _find_leaked_paths,
    _has_deprecated_on_event,
    _has_route,
    _has_test_function,
    _safe_parse,
)

REQUIRED_LLMOPS_FILES = (
    "src/llm_app.py",
    "src/guardrails.py",
    "src/llm_observability.py",
    "prompts/registry.yaml",
    "evals/eval_suite.py",
    "app/main.py",
    "tests/test_smoke.py",
    "requirements.txt",
    "Dockerfile",
    ".github/workflows/ci-cd.yml",
    "monitoring/prometheus.yml",
)

SECRET_LITERAL_RE = re.compile(r"(?:gsk_[A-Za-z0-9]{12,}|sk-[A-Za-z0-9_\-]{20,}|ghp_[A-Za-z0-9]{16,})")


def _imports_name(tree: ast.AST | None, suffix: str) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name == suffix or a.name.endswith(f".{suffix}") for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == suffix or node.module.endswith(f".{suffix}"):
                return True
    return False


def _has_pydantic_model(tree: ast.AST | None) -> bool:
    if tree is None:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                if (isinstance(base, ast.Name) and base.id == "BaseModel") or (
                    isinstance(base, ast.Attribute) and base.attr == "BaseModel"
                ):
                    return True
    return False


def _check_llmops_cicd(text: str) -> str | None:
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return f".github/workflows/ci-cd.yml is invalid YAML: {exc}"
    if not isinstance(doc, dict) or not isinstance(doc.get("jobs"), dict):
        return ".github/workflows/ci-cd.yml must define a valid jobs mapping."
    if "evals/eval_suite.py" not in text:
        return ".github/workflows/ci-cd.yml must run the evals/eval_suite.py LLMOps evaluation gate."
    if any(tok in text for tok in ("AZURE_CREDENTIALS", "AWS_SECRET_ACCESS_KEY", "GCP_SA_KEY", "credentials_json")):
        return ".github/workflows/ci-cd.yml must use OIDC, never static cloud credentials."
    return None


def judge_generated_llmops_project(ir: NotebookIR, files: dict[str, str]) -> JudgeVerdict:
    """Run the 14-check LLMOps Judge verifying prompts, guardrails, telemetry, evals, and CI/CD."""
    feedback: list[str] = []
    checks: list[dict[str, object]] = []
    passed = 0

    def _rec(cid: int, name: str, ok: bool, detail: str = "") -> None:
        nonlocal passed
        if ok:
            passed += 1
        else:
            feedback.append(detail or f"{name} check failed.")
        checks.append({"id": cid, "name": name, "passed": ok, "detail": detail})

    missing = [p for p in REQUIRED_LLMOPS_FILES if p not in files or not files[p].strip()]
    _rec(1, "LLMOps Artifacts", not missing, "All 11 LLMOps artifacts present" if not missing else f"Missing: {', '.join(missing)}")

    app_code = files.get("app/main.py", "")
    app_tree = _safe_parse(app_code)
    has_endpoints = (
        _has_route(app_tree, "get", "/health")
        and (_has_route(app_tree, "post", "/chat") or _has_route(app_tree, "post", "/generate"))
        and _has_route(app_tree, "get", "/metrics")
        and _has_route(app_tree, "get", "/monitor")
    )
    _rec(2, "Serving & Monitor API", has_endpoints, "GET /health, /metrics, /monitor & POST /chat" if has_endpoints else "app/main.py must expose /health, /chat (or /generate), /metrics, and /monitor.")

    llm_code = files.get("src/llm_app.py", "")
    llm_tree = _safe_parse(llm_code)
    reg_ok = False
    try:
        reg_doc = yaml.safe_load(files.get("prompts/registry.yaml", ""))
        reg_ok = isinstance(reg_doc, dict) and isinstance(reg_doc.get("prompts"), dict) and "registry.yaml" in llm_code
    except yaml.YAMLError:
        reg_ok = False
    _rec(3, "Prompt Registry", reg_ok, "Versioned prompts/registry.yaml wired" if reg_ok else "src/llm_app.py must load versioned prompts from prompts/registry.yaml.")

    obs_ok = _imports_name(llm_tree, "llm_observability") or _imports_name(app_tree, "llm_observability")
    _rec(4, "LLM Observability", obs_ok, "Token/latency/cost telemetry wired" if obs_ok else "Import src.llm_observability to track tokens, latency, and cost.")

    guard_ok = _imports_name(llm_tree, "guardrails") or _imports_name(app_tree, "guardrails")
    _rec(5, "Safety Guardrails", guard_ok, "Input/output guardrails imported" if guard_ok else "Import src.guardrails for prompt-injection and PII checks.")

    schema_ok = _has_pydantic_model(app_tree) or _has_pydantic_model(llm_tree)
    _rec(6, "Pydantic Schemas", schema_ok, "Explicit BaseModel API schemas" if schema_ok else "Define explicit Pydantic BaseModel request/response schemas.")

    leaked_secrets = [p for p, c in files.items() if SECRET_LITERAL_RE.search(c)]
    _rec(7, "No Static Secrets", not leaked_secrets, "Zero hardcoded provider keys" if not leaked_secrets else f"Potential secret literal in: {', '.join(leaked_secrets)}")

    leaked_paths = _find_leaked_paths(ir, files)
    _rec(8, "No Hardcoded Paths", not leaked_paths, "Zero leaked local/Colab paths" if not leaked_paths else f"Leaked paths: {', '.join(leaked_paths)}")

    docker_err = _check_dockerfile(files.get("Dockerfile", ""))
    _rec(9, "Hardened Dockerfile", docker_err is None, "Multi-stage non-root runtime" if docker_err is None else docker_err)

    cicd_err = _check_llmops_cicd(files.get(".github/workflows/ci-cd.yml", ""))
    _rec(10, "CI/CD + Eval Gate", cicd_err is None, "Valid OIDC YAML running eval_suite.py" if cicd_err is None else cicd_err)

    test_tree = _safe_parse(files.get("tests/test_smoke.py", ""))
    _rec(11, "Smoke Tests", _has_test_function(test_tree), "pytest test_* functions present" if _has_test_function(test_tree) else "tests/test_smoke.py must define test_* functions.")

    eval_tree = _safe_parse(files.get("evals/eval_suite.py", ""))
    _rec(12, "Eval Harness", eval_tree is not None and "def run_evals" in files.get("evals/eval_suite.py", ""), "Offline evals/eval_suite.py verified" if eval_tree is not None else "evals/eval_suite.py must parse cleanly and define run_evals().")

    pkgs = {
        re.split(r"[<>=!~;\[\s]", ln.split("#", 1)[0].strip(), maxsplit=1)[0].lower().replace("_", "-")
        for ln in files.get("requirements.txt", "").splitlines()
        if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("-")
    }
    missing_pkgs = sorted({"fastapi", "uvicorn", "pydantic", "pyyaml", "httpx"} - pkgs)
    _rec(13, "Dependencies Pinned", not missing_pkgs, "Core LLMOps packages declared" if not missing_pkgs else f"Missing packages: {', '.join(missing_pkgs)}")

    modern_ok = not _has_deprecated_on_event(app_tree)
    _rec(14, "FastAPI Lifespan", modern_ok, "No deprecated @app.on_event" if modern_ok else "Replace @app.on_event with FastAPI lifespan.")

    score = round(passed / 14, 2)
    return JudgeVerdict(approved=len(feedback) == 0, score=score, feedback=feedback, checks=checks)
