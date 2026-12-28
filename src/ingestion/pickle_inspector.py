import io
import pickletools
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from app.schemas import NotebookCellIR, NotebookIR
from src.ingestion.analyzer import map_frameworks_and_pins
from src.ingestion.parser import NotebookIngestionError

DANGEROUS_PICKLE_MODULES: set[str] = {
    "os",
    "posix",
    "nt",
    "subprocess",
    "commands",
    "popen2",
    "shutil",
    "socket",
    "urllib",
    "http",
    "ftplib",
    "ctypes",
    "importlib",
    "runpy",
    "webbrowser",
    "pty",
    "codecs",
    "builtins",
    "__builtin__",
    "operator",
    "sys",
    "gc",
}

SAFE_BUILTIN_ALLOWLIST: set[tuple[str, str]] = {
    ("builtins", "getattr"),
    ("builtins", "slice"),
    ("builtins", "set"),
    ("builtins", "frozenset"),
    ("builtins", "range"),
    ("builtins", "complex"),
    ("builtins", "bytes"),
    ("builtins", "bytearray"),
    ("builtins", "dict"),
    ("builtins", "list"),
    ("builtins", "tuple"),
    ("builtins", "int"),
    ("builtins", "float"),
    ("builtins", "str"),
    ("builtins", "bool"),
    ("__builtin__", "getattr"),
    ("__builtin__", "set"),
    ("__builtin__", "slice"),
}

SAFE_REDUCE_BLOCKLIST: set[tuple[str, str]] = {
    ("builtins", "eval"),
    ("builtins", "exec"),
    ("builtins", "compile"),
    ("builtins", "__import__"),
    ("builtins", "open"),
    ("builtins", "input"),
    ("builtins", "breakpoint"),
    ("__builtin__", "eval"),
    ("__builtin__", "exec"),
    ("__builtin__", "__import__"),
    ("__builtin__", "open"),
    ("operator", "attrgetter"),
    ("operator", "methodcaller"),
}

# Exact allowlist for harmless numpy/sklearn helper names inside pickle streams
KNOWN_ML_ROOTS: set[str] = {
    "sklearn",
    "xgboost",
    "lightgbm",
    "catboost",
    "torch",
    "tensorflow",
    "keras",
    "scipy",
    "statsmodels",
    "pandas",
    "numpy",
    "joblib",
}

_MAX_DECOMPRESSED_BYTES = 50 * 1024 * 1024
_MAX_OPS = 500_000


@dataclass
class PickleInspection:
    protocol: int
    globals_found: list[str] = field(default_factory=list)
    root_modules: list[str] = field(default_factory=list)
    feature_names_hint: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    compressed: bool = False


def _maybe_decompress(raw_bytes: bytes) -> tuple[bytes, bool]:
    """Handle raw pickle or zlib-compressed joblib .pkl payloads safely with bounded output."""
    if not raw_bytes:
        raise NotebookIngestionError("Uploaded .pkl file is empty.")
    # Standard pickle protocols 2..5 start with 0x80 <proto>
    if raw_bytes[0:1] == b"\x80" and len(raw_bytes) >= 2 and 2 <= raw_bytes[1] <= 5:
        return raw_bytes, False
    # Protocol 0/1 ASCII pickles often start with '(' or 'c' or '}' or ']'
    if raw_bytes[0:1] in {b"(", b"c", b"}", b"]", b"I", b"S", b"V"}:
        return raw_bytes, False
    # zlib header used by compressed joblib dumps
    if raw_bytes[0:1] == b"\x78" and len(raw_bytes) >= 2 and raw_bytes[1] in {0x01, 0x5E, 0x9C, 0xDA}:
        try:
            decomp = zlib.decompressobj()
            out = decomp.decompress(raw_bytes, _MAX_DECOMPRESSED_BYTES + 1)
            if len(out) > _MAX_DECOMPRESSED_BYTES or not decomp.eof:
                raise NotebookIngestionError(
                    "Compressed .pkl artifact exceeds safe decompression limit."
                )
            return out, True
        except zlib.error as exc:
            raise NotebookIngestionError(f"Invalid compressed .pkl file: {exc}") from exc
    raise NotebookIngestionError(
        "Unsupported or corrupted .pkl binary header (expected Python pickle protocol 0-5 or zlib-compressed joblib)."
    )


def _is_dangerous_global(mod: str, name: str) -> bool:
    root = mod.split(".")[0]
    if (mod, name) in SAFE_REDUCE_BLOCKLIST or (root, name) in SAFE_REDUCE_BLOCKLIST:
        return True
    if root in DANGEROUS_PICKLE_MODULES and (root, name) not in SAFE_BUILTIN_ALLOWLIST:
        return True
    return False


_NOISE_STRINGS: set[str] = {
    "_reconstruct",
    "ndarray",
    "dtype",
    "scalar",
    "O8",
    "f8",
    "f4",
    "i8",
    "i4",
    "b1",
    "C",
    "F",
    "copyreg",
    "n_features_in_",
    "feature_names_in_",
    "feature_names",
    "columns",
}


def _is_feature_name_candidate(s: str) -> bool:
    if not (1 <= len(s) <= 64):
        return False
    if s in _NOISE_STRINGS or "\n" in s:
        return False
    if s.startswith(("sklearn", "numpy", "pandas", "xgboost", "lightgbm", "catboost", "torch", "<", ">", "|", "_")):
        return False
    return True


def _extract_globals_and_strings(stream: bytes) -> tuple[int, list[str], list[str]]:
    """Walk pickle opcodes statically via pickletools.genops (with memo tracking) without executing code."""
    protocol = 0
    globals_found: list[str] = []
    dangerous: list[str] = []
    str_stack: list[str | None] = []
    memo: dict[int, str | None] = {}
    memo_idx = 0
    last_val: str | None = None
    feature_hints: list[str] = []
    capture_features = False
    feature_window = 0

    try:
        op_count = 0
        for opcode, arg, _pos in pickletools.genops(io.BytesIO(stream)):
            op_count += 1
            if op_count > _MAX_OPS:
                raise NotebookIngestionError("Uploaded .pkl exceeds safe opcode inspection limit.")

            name = opcode.name
            if name == "PROTO" and isinstance(arg, int):
                protocol = arg
            elif name == "GLOBAL" and isinstance(arg, str):
                parts = arg.split()
                if len(parts) == 2:
                    mod, obj = parts[0], parts[1]
                    globals_found.append(f"{mod}.{obj}")
                    if _is_dangerous_global(mod, obj):
                        dangerous.append(f"{mod}.{obj}")
                last_val = None
            elif name == "STACK_GLOBAL":
                obj = str_stack.pop() if str_stack else None
                mod = str_stack.pop() if str_stack else None
                if mod and obj:
                    globals_found.append(f"{mod}.{obj}")
                    if _is_dangerous_global(mod, obj):
                        dangerous.append(f"{mod}.{obj}")
                elif mod is None or obj is None:
                    # Unknown dynamic STACK_GLOBAL target — fail closed
                    dangerous.append("<dynamic STACK_GLOBAL>")
                last_val = None
            elif name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}:
                if isinstance(arg, str):
                    str_stack.append(arg)
                    last_val = arg
                    if len(str_stack) > 64:
                        str_stack = str_stack[-64:]
                    if arg in {"feature_names_in_", "feature_names", "columns"}:
                        capture_features = True
                        feature_window = 80
                    elif capture_features and _is_feature_name_candidate(arg):
                        if arg not in feature_hints:
                            feature_hints.append(arg)
            elif name == "MEMOIZE":
                memo[memo_idx] = last_val
                memo_idx += 1
            elif name in {"PUT", "BINPUT", "LONG_BINPUT"} and isinstance(arg, int):
                memo[arg] = last_val
            elif name in {"GET", "BINGET", "LONG_BINGET"} and isinstance(arg, int):
                val = memo.get(arg)
                str_stack.append(val)
                last_val = val
                if len(str_stack) > 64:
                    str_stack = str_stack[-64:]
            elif name in {"TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE", "DICT", "EMPTY_DICT", "LIST", "EMPTY_LIST", "NEWOBJ", "NEWOBJ_EX", "REDUCE", "BUILD", "POP", "POP_MARK"}:
                if name == "POP" and str_stack:
                    str_stack.pop()
                elif name == "STACK_GLOBAL":
                    pass
                last_val = None
            elif name == "STOP":
                break

            if capture_features:
                feature_window -= 1
                if feature_window <= 0:
                    capture_features = False
    except NotebookIngestionError:
        raise
    except Exception as exc:
        raise NotebookIngestionError(f"Failed to safely inspect .pkl opcodes: {exc}") from exc

    if dangerous:
        uniq = ", ".join(sorted(set(dangerous))[:8])
        raise NotebookIngestionError(
            f"Rejected unsafe .pkl artifact: forbidden executable global(s) detected: {uniq}"
        )

    return protocol, sorted(set(globals_found)), feature_hints[:32]


def inspect_pickle_bytes(raw_bytes: bytes) -> PickleInspection:
    """Statically inspect a .pkl/.joblib model artifact without ever unpickling it."""
    payload, compressed = _maybe_decompress(raw_bytes)
    protocol, globals_found, feature_hints = _extract_globals_and_strings(payload)

    root_modules = sorted(
        {
            g.split(".")[0]
            for g in globals_found
            if g.split(".")[0] in KNOWN_ML_ROOTS
        }
    )
    if not globals_found:
        raise NotebookIngestionError(
            "Uploaded .pkl does not appear to contain a recognizable serialized ML object."
        )

    warnings = [
        "Model .pkl was inspected statically with pickletools (never unpickled on the control plane); verify artifact provenance before deploying.",
        "Bundled uploaded artifact at models/model.pkl for serving.",
    ]
    if compressed:
        warnings.append("Detected zlib-compressed joblib pickle stream.")
    if not root_modules:
        warnings.append(
            "No standard ML framework root module detected in pickle globals; defaulting to scikit-learn/joblib serving wrapper."
        )

    return PickleInspection(
        protocol=protocol,
        globals_found=globals_found,
        root_modules=root_modules or ["sklearn", "joblib"],
        feature_names_hint=feature_hints,
        warnings=warnings,
        compressed=compressed,
    )


def parse_pickle_bytes(raw_bytes: bytes, filename: str = "model.pkl") -> NotebookIR:
    """Convert a statically inspected .pkl artifact into NotebookIR for the refactoring pipeline."""
    info = inspect_pickle_bytes(raw_bytes)
    imports = sorted(set(info.root_modules + ["joblib", "numpy", "pandas"]))
    frameworks, _ = map_frameworks_and_pins(imports)

    clean_name = Path(filename).name or "model.pkl"
    classes_summary = "\n".join(f"#   - {g}" for g in info.globals_found[:40])
    features_summary = (
        f"# Feature hints detected: {info.feature_names_hint}\n"
        if info.feature_names_hint
        else "# Feature hints detected: none (define explicit numeric feature schema)\n"
    )

    synthetic_source = (
        f"# Pre-trained model artifact uploaded: {clean_name}\n"
        f"# Pickle protocol: {info.protocol} (compressed={info.compressed})\n"
        f"# Artifact bundled at: models/model.pkl\n"
        f"# Detected serialized classes/globals:\n{classes_summary}\n"
        f"{features_summary}"
        "# Build a FastAPI inference service that loads models/model.pkl lazily via lifespan,\n"
        "# validates inputs with Pydantic v2 schemas, exposes GET /health and POST /predict,\n"
        "# provides a minimal src/data.py + src/train.py MLflow scaffold matching the model type,\n"
        "# and includes tests/test_smoke.py (testing GET /health and POST /predict 422 validation).\n"
    )

    return NotebookIR(
        notebook_name=clean_name,
        nbformat_version=f"pickle-{info.protocol}",
        cells=[
            NotebookCellIR(
                index=0,
                cell_type="code",
                source=synthetic_source,
                stripped_magics=[],
                detected_paths=[],
            )
        ],
        imports=imports,
        detected_frameworks=frameworks,
        functions=[],
        removed_magics=[],
        hardcoded_paths=[],
        data_dependencies=["models/model.pkl"],
        gpu_assumptions=[],
        warnings=info.warnings,
        input_type="pickle",
        model_artifact_path="models/model.pkl",
        model_globals=info.globals_found[:60],
        feature_names_hint=info.feature_names_hint,
    )
