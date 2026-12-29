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


def _scan_opcodes_chunk(
    chunk: bytes,
    state: dict[str, object],
) -> tuple[int, bool]:
    """Scan one pickle chunk or frame statically, updating shared state.

    Returns (bytes_consumed_hint, saw_stop).
    """
    globals_found: list[str] = state["globals_found"]  # type: ignore[assignment]
    dangerous: list[str] = state["dangerous"]  # type: ignore[assignment]
    str_stack: list[str | None] = state["str_stack"]  # type: ignore[assignment]
    memo: dict[int, str | None] = state["memo"]  # type: ignore[assignment]
    feature_hints: list[str] = state["feature_hints"]  # type: ignore[assignment]
    last_val: str | None = state["last_val"]  # type: ignore[assignment]
    saw_stop = False
    last_pos = 0

    try:
        for opcode, arg, pos in pickletools.genops(io.BytesIO(chunk)):
            last_pos = pos
            state["op_count"] = int(state["op_count"]) + 1  # type: ignore[arg-type]
            if int(state["op_count"]) > _MAX_OPS:  # type: ignore[arg-type]
                raise NotebookIngestionError("Uploaded .pkl exceeds safe opcode inspection limit.")

            name = opcode.name
            if name == "PROTO" and isinstance(arg, int):
                state["protocol"] = arg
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
                    dangerous.append("<dynamic STACK_GLOBAL>")
                last_val = None
            elif name in {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}:
                if isinstance(arg, str):
                    str_stack.append(arg)
                    last_val = arg
                    if len(str_stack) > 64:
                        del str_stack[:-64]
                    if arg in {"feature_names_in_", "feature_names", "columns"}:
                        state["capture_features"] = True
                        state["feature_window"] = 80
                    elif state["capture_features"] and _is_feature_name_candidate(arg):
                        if arg not in feature_hints:
                            feature_hints.append(arg)
            elif name == "MEMOIZE":
                memo_idx = int(state["memo_idx"])  # type: ignore[arg-type]
                memo[memo_idx] = last_val
                state["memo_idx"] = memo_idx + 1
            elif name in {"PUT", "BINPUT", "LONG_BINPUT"} and isinstance(arg, int):
                memo[arg] = last_val
            elif name in {"GET", "BINGET", "LONG_BINGET"} and isinstance(arg, int):
                val = memo.get(arg)
                str_stack.append(val)
                last_val = val
                if len(str_stack) > 64:
                    del str_stack[:-64]
            elif name in {"TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE", "DICT", "EMPTY_DICT", "LIST", "EMPTY_LIST", "NEWOBJ", "NEWOBJ_EX", "REDUCE", "BUILD", "POP", "POP_MARK"}:
                if name == "POP" and str_stack:
                    str_stack.pop()
                last_val = None
            elif name == "STOP":
                saw_stop = True
                break

            if state["capture_features"]:
                win = int(state["feature_window"]) - 1  # type: ignore[arg-type]
                state["feature_window"] = win
                if win <= 0:
                    state["capture_features"] = False
    except ValueError as exc:
        msg = str(exc)
        # In joblib-framed streams, each frame between raw numpy payloads ends without STOP.
        if "pickle exhausted before seeing STOP" in msg and state.get("allow_joblib_frames"):
            pass
        elif state.get("allow_joblib_frames") and "joblib.numpy_pickle.NumpyArrayWrapper" in globals_found:
            pass
        else:
            raise NotebookIngestionError(f"Failed to safely inspect .pkl opcodes: {exc}") from exc

    state["last_val"] = last_val
    return last_pos, saw_stop


def _extract_globals_and_strings(stream: bytes) -> tuple[int, list[str], list[str]]:
    """Walk pickle opcodes statically via pickletools.genops (including joblib framed streams) without executing code."""
    import struct

    is_joblib_stream = b"joblib.numpy_pickle" in stream and b"NumpyArrayWrapper" in stream
    state: dict[str, object] = {
        "protocol": 0,
        "globals_found": [],
        "dangerous": [],
        "str_stack": [],
        "memo": {},
        "memo_idx": 0,
        "last_val": None,
        "feature_hints": [],
        "capture_features": False,
        "feature_window": 0,
        "op_count": 0,
        "allow_joblib_frames": is_joblib_stream,
    }

    try:
        if is_joblib_stream and stream[0:1] == b"\x80" and len(stream) >= 11 and stream[2:3] == b"\x95":
            state["protocol"] = stream[1]
            pos = 2
            while pos < len(stream):
                if stream[pos : pos + 1] == b"\x95" and pos + 9 <= len(stream):
                    flen = struct.unpack_from("<Q", stream, pos + 1)[0]
                    frame_end = pos + 9 + flen
                    if 0 < flen <= len(stream) - pos - 9:
                        _, stopped = _scan_opcodes_chunk(stream[pos:frame_end], state)
                        pos = frame_end
                        if stopped:
                            break
                        continue
                # Skip raw aligned numpy array bytes emitted by joblib until the next valid FRAME marker.
                next_pos = stream.find(b"\x95", pos + 1)
                if next_pos == -1:
                    break
                pos = next_pos
        else:
            _scan_opcodes_chunk(stream, state)
    except NotebookIngestionError:
        raise
    except Exception as exc:
        raise NotebookIngestionError(f"Failed to safely inspect .pkl opcodes: {exc}") from exc

    dangerous: list[str] = state["dangerous"]  # type: ignore[assignment]
    if dangerous:
        uniq = ", ".join(sorted(set(dangerous))[:8])
        raise NotebookIngestionError(
            f"Rejected unsafe .pkl artifact: forbidden executable global(s) detected: {uniq}"
        )

    globals_found: list[str] = state["globals_found"]  # type: ignore[assignment]
    feature_hints: list[str] = state["feature_hints"]  # type: ignore[assignment]
    return int(state["protocol"]), sorted(set(globals_found)), feature_hints[:32]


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
