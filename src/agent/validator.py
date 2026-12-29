import ast
import re
from pathlib import PurePosixPath

REQUIRED_PYTHON_FILES = (
    "src/data.py",
    "src/train.py",
    "src/predict.py",
    "app/main.py",
    "tests/test_smoke.py",
)

FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"^\s*(?:!|%{1,2})\S", re.MULTILINE), "Leftover IPython/shell magic"),
    (
        re.compile(
            r"""(?:sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,}|AKIA[0-9A-Z]{16})"""
        ),
        "Potential hardcoded token/secret",
    ),
    (
        re.compile(
            r"""\b(?:AZURE_CLIENT_SECRET|AZURE_CREDENTIALS|AWS_SECRET_ACCESS_KEY|OPENAI_API_KEY|GITHUB_TOKEN|CLIENT_SECRET)\s*=\s*['"][^'"]+['"]"""
        ),
        "Hardcoded credential assignment",
    ),
]


def is_safe_relative_path(rel_path: str) -> bool:
    """Return True iff rel_path is a clean relative POSIX path without traversal."""
    if not rel_path or "\x00" in rel_path or "\\" in rel_path:
        return False
    p = PurePosixPath(rel_path)
    if p.is_absolute() or ":" in p.parts[0]:
        return False
    if any(part in ("..", "") for part in p.parts):
        return False
    return True


TYPING_NAMES = {"Any", "Optional", "Union", "Literal", "Callable", "Iterator", "Sequence", "Mapping"}


def _ast_security_lint(path: str, tree: ast.AST) -> list[str]:
    errors: list[str] = []
    imported_names: set[str] = set()
    defined_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_names.add((alias.asname or alias.name).split(".")[0])
                if alias.name == "google.colab" or alias.name.startswith("google.colab."):
                    errors.append(f"{path}: Lint violation - google.colab import is not allowed")
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                imported_names.add(alias.asname or alias.name)
            if node.module == "google.colab" or node.module.startswith("google.colab."):
                errors.append(f"{path}: Lint violation - google.colab import is not allowed")
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            defined_names.add(node.name)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    dec_name = None
                    if isinstance(dec, ast.Name):
                        dec_name = dec.id
                    elif isinstance(dec, ast.Call):
                        if isinstance(dec.func, ast.Name):
                            dec_name = dec.func.id
                        elif isinstance(dec.func, ast.Attribute):
                            dec_name = dec.func.attr
                    if dec_name in {"validator", "root_validator"}:
                        errors.append(
                            f"{path}: Lint violation - deprecated Pydantic v1 @{dec_name} decorator at line {node.lineno} "
                            "(use @field_validator or @model_validator)"
                        )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in {"eval", "exec"}:
                errors.append(f"{path}: Lint violation - unsafe {func.id}() call at line {node.lineno}")
            elif (
                isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
                and func.attr == "system"
            ):
                errors.append(f"{path}: Lint violation - unsafe os.system() call at line {node.lineno}")
            elif isinstance(func, ast.Name) and func.id in {
                "conlist", "conset", "constr", "conint", "confloat", "condecimal",
            }:
                for kw in node.keywords:
                    if kw.arg in {"min_items", "max_items", "regex"}:
                        replacement = {"min_items": "min_length", "max_items": "max_length", "regex": "pattern"}[kw.arg]
                        errors.append(
                            f"{path}: Lint violation - Pydantic v1 argument '{kw.arg}' in {func.id}() "
                            f"at line {node.lineno} (use '{replacement}=')"
                        )

    # Catch missing typing imports (e.g. `model: Any = None` without `from typing import Any`)
    missing_typing: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in TYPING_NAMES
            and node.id not in imported_names
            and node.id not in defined_names
        ):
            missing_typing.add(node.id)
    if missing_typing:
        names = ", ".join(sorted(missing_typing))
        errors.append(f"{path}: Lint violation - undefined typing name(s): {names} (missing from typing import)")

    return errors


def validate_python_file(path: str, content: str) -> list[str]:
    """Run AST syntax check and static security/lint checks on a generated Python file."""
    errors: list[str] = []
    if not content.strip():
        if path.endswith("__init__.py"):
            return []
        return [f"{path}: generated file is empty"]

    tree: ast.AST | None = None
    try:
        tree = ast.parse(content, filename=path)
    except SyntaxError as exc:
        errors.append(f"{path}: SyntaxError at line {exc.lineno}, col {exc.offset}: {exc.msg}")

    if tree is not None:
        errors.extend(_ast_security_lint(path, tree))

    for pattern, reason in FORBIDDEN_PATTERNS:
        if pattern.search(content):
            errors.append(f"{path}: Lint violation - {reason}")

    return errors


def validate_generated_project(
    files: dict[str, str],
    required_files: tuple[str, ...] | None = None,
) -> list[str]:
    """Validate path safety, required files, AST syntax, and lint rules across the generated repo."""
    errors: list[str] = []

    for path in sorted(files.keys()):
        if not is_safe_relative_path(path):
            errors.append(f"Unsafe relative path in generated output: {path}")

    for req_path in (required_files if required_files is not None else REQUIRED_PYTHON_FILES):
        if req_path not in files:
            errors.append(f"Missing required generated file: {req_path}")

    for path, content in sorted(files.items()):
        if path.endswith(".py") and is_safe_relative_path(path):
            errors.extend(validate_python_file(path, content))

    return errors
