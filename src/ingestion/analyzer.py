import ast
import re
from dataclasses import dataclass, field

MAGIC_LINE_RE = re.compile(r"^\s*(?:!|%{1,2})\S.*$")
CELL_SHELL_MAGIC_RE = re.compile(r"^\s*%%(?:bash|sh|shell|script|perl|ruby|cmd|powershell)\b", re.IGNORECASE)
LOCAL_PATH_RE = re.compile(
    r"""(['"])((?:/content/|/Users/|/home/|/tmp/|/mnt/|[A-Za-z]:\\{1,2}|[A-Za-z]:/)[^'"]+)\1"""
)
DATA_FILE_RE = re.compile(
    r"""(['"])([^'"]+\.(?:csv|parquet|json|xlsx|xls|pkl|joblib|pt|pth|h5|onnx))\1""",
    re.IGNORECASE,
)
GPU_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\.to\(\s*['\"]cuda(?::\d+)?['\"]\s*\)"), "Explicit .to('cuda') device placement"),
    (re.compile(r"\btorch\.cuda\b"), "torch.cuda API usage"),
    (re.compile(r"\.cuda\(\s*\)"), "Direct .cuda() tensor/model call"),
    (re.compile(r"list_physical_devices\(\s*['\"]GPU['\"]\s*\)"), "TensorFlow GPU device check"),
    (re.compile(r"device_map\s*=\s*['\"]auto['\"]"), "Auto GPU device_map"),
]
COLAB_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\bgoogle\.colab\b"),
    re.compile(r"\bdrive\.mount\s*\("),
    re.compile(r"\bfiles\.upload\s*\("),
    re.compile(r"\bfiles\.download\s*\("),
]

EDA_ONLY_MODULES: set[str] = {"matplotlib", "seaborn", "plotly", "IPython"}

FRAMEWORK_MAP: dict[str, str] = {
    "sklearn": "scikit-learn",
    "cv2": "opencv-python-headless",
    "PIL": "pillow",
    "torch": "torch",
    "tensorflow": "tensorflow",
    "keras": "keras",
    "xgboost": "xgboost",
    "lightgbm": "lightgbm",
    "catboost": "catboost",
    "pandas": "pandas",
    "numpy": "numpy",
    "mlflow": "mlflow",
    "scipy": "scipy",
    "statsmodels": "statsmodels",
    "openai": "openai",
    "anthropic": "anthropic",
    "langchain": "langchain",
    "chromadb": "chromadb",
    "faiss": "faiss-cpu",
    "sentence_transformers": "sentence-transformers",
    "tiktoken": "tiktoken",
}

PINNED_VERSIONS: dict[str, str] = {
    "scikit-learn": "scikit-learn==1.5.2",
    "opencv-python-headless": "opencv-python-headless==4.10.0.84",
    "pillow": "pillow==11.0.0",
    "pandas": "pandas==2.2.3",
    "numpy": "numpy==2.1.3",
    "mlflow": "mlflow==2.17.2",
    "sqlalchemy": "sqlalchemy==2.0.36",
    "torch": "torch==2.5.1",
    "tensorflow": "tensorflow==2.18.0",
    "keras": "keras==3.6.0",
    "xgboost": "xgboost==2.1.2",
    "lightgbm": "lightgbm==4.5.0",
    "catboost": "catboost==1.2.7",
    "scipy": "scipy==1.14.1",
    "statsmodels": "statsmodels==0.14.4",
    "joblib": "joblib==1.4.2",
    "fastapi": "fastapi==0.115.5",
    "uvicorn": "uvicorn[standard]==0.32.1",
    "pydantic": "pydantic==2.10.2",
}


@dataclass
class CellAnalysis:
    cleaned_source: str
    stripped_magics: list[str] = field(default_factory=list)
    detected_paths: list[str] = field(default_factory=list)
    data_dependencies: list[str] = field(default_factory=list)
    gpu_assumptions: list[str] = field(default_factory=list)
    colab_usages: list[str] = field(default_factory=list)
    eda_imports: list[str] = field(default_factory=list)
    imports: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)


def strip_magics_and_colab(source: str) -> tuple[str, list[str], list[str]]:
    """Remove IPython/shell magics and flag Colab-specific calls without executing code."""
    lines = source.splitlines()
    if lines and CELL_SHELL_MAGIC_RE.match(lines[0]):
        stripped = [line.strip() for line in lines if line.strip()]
        return "", stripped, []

    kept_lines: list[str] = []
    removed_magics: list[str] = []
    colab_usages: list[str] = []

    for line in lines:
        if MAGIC_LINE_RE.match(line):
            removed_magics.append(line.strip())
            continue
        if any(pat.search(line) for pat in COLAB_PATTERNS):
            colab_usages.append(line.strip())
            kept_lines.append(f"# REMOVED_COLAB_SPECIFIC: {line}")
            continue
        kept_lines.append(line)

    return "\n".join(kept_lines).strip(), removed_magics, colab_usages


def extract_ast_symbols(source: str) -> tuple[list[str], list[str]]:
    """Extract imports and function names via AST (with regex fallback)."""
    imports: list[str] = []
    functions: list[str] = []

    if not source.strip():
        return imports, functions

    try:
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module.split(".")[0])
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
    except SyntaxError:
        for match in re.finditer(
            r"^\s*(?:import|from)\s+([a-zA-Z_][\w]*)", source, re.MULTILINE
        ):
            imports.append(match.group(1))
        for match in re.finditer(
            r"^\s*(?:async\s+)?def\s+([a-zA-Z_][\w]*)\s*\(", source, re.MULTILINE
        ):
            functions.append(match.group(1))

    return sorted(set(imports)), sorted(set(functions))


def analyze_code_cell(source: str) -> CellAnalysis:
    """Analyze a single notebook code cell statically."""
    cleaned, stripped_magics, colab_usages = strip_magics_and_colab(source)
    detected_paths = [m.group(2) for m in LOCAL_PATH_RE.finditer(cleaned)]
    data_deps = [m.group(2) for m in DATA_FILE_RE.finditer(cleaned)]
    gpu_assumptions = [
        label for pat, label in GPU_PATTERNS if pat.search(cleaned)
    ]
    imports, functions = extract_ast_symbols(cleaned)
    eda_imports = sorted(mod for mod in imports if mod in EDA_ONLY_MODULES)

    return CellAnalysis(
        cleaned_source=cleaned,
        stripped_magics=stripped_magics,
        detected_paths=sorted(set(detected_paths)),
        data_dependencies=sorted(set(data_deps)),
        gpu_assumptions=sorted(set(gpu_assumptions)),
        colab_usages=colab_usages,
        eda_imports=eda_imports,
        imports=imports,
        functions=functions,
    )


def map_frameworks_and_pins(imports: list[str]) -> tuple[list[str], list[str]]:
    """Map detected import names to ML frameworks and pinned pip requirements."""
    frameworks: set[str] = set()
    pkgs: set[str] = {"fastapi", "uvicorn", "pydantic", "mlflow", "joblib", "sqlalchemy"}

    for mod in imports:
        pkg = FRAMEWORK_MAP.get(mod)
        if pkg:
            frameworks.add(pkg)
            pkgs.add(pkg)

    pins = sorted(PINNED_VERSIONS.get(p, p) for p in pkgs)
    return sorted(frameworks), pins
