import re
from dataclasses import dataclass, field
from pathlib import Path

from app.schemas import NotebookIR
from src.agent.judge import judge_generated_project
from src.agent.llm_client import LLMClient
from src.agent.refactorer import filter_safe_llm_files, merge_project_files
from src.agent.validator import validate_generated_project

DEBUG_SYSTEM_PROMPT = """You are a senior MLOps Runtime Debugger Agent.
You receive a concrete runtime or CI/CD failure traceback plus ONLY the affected project files.
Diagnose the exact root cause and return a JSON object mapping ONLY the modified Python file path(s)
to their complete, fixed file content (no markdown fences, no commentary, no unchanged files).
Rules:
- Never modify or emit protected infrastructure files (Dockerfile, .dockerignore, .github/workflows/ci-cd.yml, src/mlflow_utils.py, dvc.yaml).
- Never introduce eval, exec, os.system, hardcoded local/Colab paths, or static secrets.
- Keep FastAPI GET /health and POST /predict, Pydantic v2 BaseModel schemas, and MLflow tracking intact.
- Use Pydantic v2 APIs only: @field_validator / @model_validator (never @validator), and min_length/max_length/pattern (never min_items/max_items/regex).
- Do not load models at module import time."""

SECRET_SCRUB_PATTERNS = (
    re.compile(r"gsk_[A-Za-z0-9]{12,}"),
    re.compile(r"ghp_[A-Za-z0-9]{12,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{12,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AccountKey=[A-Za-z0-9+/=]{12,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{12,}", re.IGNORECASE),
)

ERROR_TYPE_RE = re.compile(
    r"\b(ModuleNotFoundError|ImportError|SyntaxError|IndentationError|NameError|"
    r"AttributeError|KeyError|TypeError|ValueError|ValidationError|AssertionError|"
    r"FileNotFoundError|RuntimeError|ZeroDivisionError|IndexError|OSError)\b"
)
TRACEBACK_FILE_RE = re.compile(r'File "([^"]+\.py)", line (\d+)')
PYTEST_FAIL_RE = re.compile(r"(?:FAILED|ERROR)\s+([^\s:]+\.py)")


@dataclass
class FailureDiagnosis:
    error_type: str
    summary: str
    failing_files: list[str] = field(default_factory=list)
    excerpt: str = ""


@dataclass
class DebugAttemptResult:
    updated_files: dict[str, str]
    patched_paths: list[str]
    rejected_warnings: list[str]
    diagnosis: FailureDiagnosis
    validation_errors: list[str]
    judge_approved: bool
    judge_score: float
    judge_feedback: list[str]
    judge_checks: list[dict[str, object]]


def scrub_log_secrets(text: str) -> str:
    """Redact credential-like substrings before storing logs or passing them to an LLM."""
    cleaned = text
    for pattern in SECRET_SCRUB_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(r"\1[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def _normalize_repo_path(raw_path: str, known_files: set[str]) -> str | None:
    posix = raw_path.replace("\\", "/")
    if posix in known_files:
        return posix
    for known in sorted(known_files, key=len, reverse=True):
        if posix.endswith("/" + known) or posix.endswith(known):
            return known
    return None


def diagnose_failure(output: str, known_files: set[str]) -> FailureDiagnosis:
    """Deterministically extract error type, failing files, and a compact traceback excerpt."""
    cleaned = scrub_log_secrets(output or "").strip()
    if not cleaned:
        return FailureDiagnosis(
            error_type="UnknownError",
            summary="Test or CI run failed with empty output.",
            failing_files=[],
            excerpt="",
        )

    lines = cleaned.splitlines()
    err_match = None
    for line in reversed(lines):
        m = ERROR_TYPE_RE.search(line)
        if m:
            err_match = (m.group(1), line.strip())
            break
    if err_match:
        error_type, summary = err_match
    elif "Could not find a version" in cleaned or "pip install" in cleaned:
        error_type = "DependencyError"
        summary = next(
            (ln.strip() for ln in reversed(lines) if "ERROR:" in ln or "No matching" in ln),
            lines[-1].strip(),
        )
    else:
        error_type = "RuntimeError"
        summary = next((ln.strip() for ln in reversed(lines) if ln.strip()), "Failure detected.")

    found: list[str] = []
    for raw_file, _lineno in TRACEBACK_FILE_RE.findall(cleaned):
        rel = _normalize_repo_path(raw_file, known_files)
        if rel and rel not in found:
            found.append(rel)
    for raw_file in PYTEST_FAIL_RE.findall(cleaned):
        rel = _normalize_repo_path(raw_file, known_files)
        if rel and rel not in found:
            found.append(rel)

    if not found:
        for candidate in ("app/main.py", "src/predict.py", "src/train.py", "tests/test_smoke.py"):
            if candidate in known_files:
                found.append(candidate)

    tail = "\n".join(lines[-120:])
    excerpt = tail[-3500:] if len(tail) > 3500 else tail
    return FailureDiagnosis(
        error_type=error_type,
        summary=summary[:260],
        failing_files=found[:6],
        excerpt=excerpt,
    )


def build_debug_prompt(
    diagnosis: FailureDiagnosis,
    files: dict[str, str],
    extra_issues: list[str] | None = None,
) -> str:
    """Construct a compact targeted prompt containing only the failing files and traceback."""
    selected: dict[str, str] = {}
    for rel in diagnosis.failing_files:
        if rel in files and rel.endswith(".py"):
            selected[rel] = files[rel][:6000]
    if "tests/test_smoke.py" in files and "tests/test_smoke.py" not in selected:
        if diagnosis.error_type in {"AssertionError", "ImportError", "ModuleNotFoundError", "ValidationError"}:
            selected["tests/test_smoke.py"] = files["tests/test_smoke.py"][:4000]
    if not selected:
        for fallback in ("app/main.py", "src/predict.py", "src/train.py", "src/data.py"):
            if fallback in files:
                selected[fallback] = files[fallback][:4000]

    parts = [
        f"Failure Type: {diagnosis.error_type}",
        f"Summary: {diagnosis.summary}",
        f"Failing Files: {', '.join(diagnosis.failing_files) or 'unknown'}",
        "",
        "Traceback / Log Excerpt:",
        diagnosis.excerpt,
    ]
    if extra_issues:
        parts.extend(["", "Additional constraints to fix:", *[f"- {x}" for x in extra_issues[:8]]])

    parts.append("\nAffected file contents:")
    for path, content in selected.items():
        parts.append(f"\n--- {path} ---\n{content}")

    if "requirements.txt" in files and diagnosis.error_type in {"ModuleNotFoundError", "ImportError", "DependencyError"}:
        parts.append(f"\n--- requirements.txt (read-only context) ---\n{files['requirements.txt'][:2000]}")

    parts.append("\nReturn ONLY a JSON object mapping modified .py file path(s) to their complete fixed contents.")
    return "\n".join(parts)


def infer_fallback_ir(files: dict[str, str], name: str = "ci-project") -> NotebookIR:
    """Build a minimal NotebookIR when running the debugger post-hoc on a saved workspace."""
    return NotebookIR(notebook_name=name, nbformat_version="4.5", cells=[])


def debug_project_files(
    failure_output: str,
    files: dict[str, str],
    llm_client: LLMClient,
    ir: NotebookIR | None = None,
    infra_files: dict[str, str] | None = None,
    required_files: tuple[str, ...] | None = None,
) -> DebugAttemptResult:
    """Diagnose a runtime/CI failure, request a minimal LLM patch, and re-run validate + judge."""
    known_files = set(files.keys())
    diagnosis = diagnose_failure(failure_output, known_files)
    prompt = build_debug_prompt(diagnosis, files)
    raw_patch = llm_client.generate_json(DEBUG_SYSTEM_PROMPT, prompt)

    safe_patch, rejected = filter_safe_llm_files(raw_patch)
    # Also forbid overwriting non-Python files via debugger
    py_patch = {k: v for k, v in safe_patch.items() if k.endswith(".py")}
    for k in set(safe_patch) - set(py_patch):
        rejected.append(f"Debugger skipped non-Python path: {k}")

    existing_py = {k: v for k, v in files.items() if k.endswith(".py") and k != "src/mlflow_utils.py"}
    protected = infra_files if infra_files is not None else {
        k: v for k, v in files.items() if not k.endswith(".py") or k == "src/mlflow_utils.py"
    }
    updated_files = merge_project_files(protected, existing_py, py_patch)
    patched_paths = sorted(k for k, v in py_patch.items() if files.get(k) != v)

    effective_ir = ir or infer_fallback_ir(updated_files)
    val_errors = validate_generated_project(updated_files, required_files=required_files)
    verdict = judge_generated_project(effective_ir, updated_files)

    return DebugAttemptResult(
        updated_files=updated_files,
        patched_paths=patched_paths,
        rejected_warnings=rejected,
        diagnosis=diagnosis,
        validation_errors=val_errors,
        judge_approved=verdict.approved,
        judge_score=verdict.score,
        judge_feedback=verdict.feedback,
        judge_checks=verdict.checks,
    )
