import io
import stat
import zipfile
from pathlib import Path, PurePosixPath

from app.schemas import NotebookCellIR, NotebookIR
from src.ingestion.analyzer import analyze_code_cell, map_frameworks_and_pins
from src.ingestion.parser import NotebookIngestionError, parse_notebook_bytes
from src.ingestion.pickle_inspector import inspect_pickle_bytes

MAX_ZIP_FILES = 200
MAX_ZIP_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
MAX_SINGLE_SOURCE_CHARS = 12_000
MAX_TOTAL_IR_CHARS = 48_000
_SKIP_PARTS = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".pytest_cache", ".ipynb_checkpoints"}


def _validate_zip_member(info: zipfile.ZipInfo) -> str | None:
    name = info.filename
    if not name or "\x00" in name or "\\" in name:
        raise NotebookIngestionError(f"Rejected unsafe archive entry: {name!r}")
    # Reject symlinks stored inside zip external_attr
    mode = info.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise NotebookIngestionError(f"Rejected symlink inside archive: {name!r}")
    p = PurePosixPath(name)
    if p.is_absolute() or (p.parts and ":" in p.parts[0]) or any(part == ".." for part in p.parts):
        raise NotebookIngestionError(f"Rejected path-traversal archive entry: {name!r}")
    if info.is_dir():
        return None
    if any(part in _SKIP_PARTS for part in p.parts) or name.endswith((".pyc", ".DS_Store")):
        return None
    return p.as_posix()


def _parse_req_lines(raw_text: str) -> list[str]:
    found: list[str] = []
    for line in raw_text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean or clean.startswith("-"):
            continue
        pkg = clean.split(";", 1)[0].split("==", 1)[0].split(">=", 1)[0].split("[", 1)[0].strip()
        if pkg:
            found.append(pkg)
    return found


def parse_project_zip_bytes(
    raw_bytes: bytes,
    filename: str = "project.zip",
) -> tuple[NotebookIR, dict[str, bytes]]:
    """Safely inspect a multi-file .zip project (.ipynb, .py, .pkl, requirements) without executing code."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_bytes))
    except zipfile.BadZipFile as exc:
        raise NotebookIngestionError(f"Invalid .zip archive: {exc}") from exc

    cells: list[NotebookCellIR] = []
    all_imports: set[str] = set()
    all_functions: set[str] = set()
    all_magics: list[str] = []
    all_paths: set[str] = set()
    all_data_deps: set[str] = set()
    all_gpu: set[str] = set()
    model_globals: set[str] = set()
    feature_hints: list[str] = []
    warnings: list[str] = []
    binary_files: dict[str, bytes] = {}
    parsed_count = 0
    total_uncompressed = 0
    total_ir_chars = 0

    with zf:
        infos = zf.infolist()
        if len(infos) > MAX_ZIP_FILES:
            raise NotebookIngestionError(
                f"Archive contains {len(infos)} entries, exceeding limit of {MAX_ZIP_FILES}."
            )

        for info in infos:
            rel_path = _validate_zip_member(info)
            if rel_path is None:
                continue
            total_uncompressed += info.file_size
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise NotebookIngestionError(
                    "Archive uncompressed size exceeds safe 50 MB inspection limit."
                )

            data = zf.read(info)
            lower = rel_path.lower()

            if lower.endswith(".ipynb"):
                parsed_count += 1
                sub_ir = parse_notebook_bytes(data, filename=rel_path)
                all_imports.update(sub_ir.imports)
                all_functions.update(sub_ir.functions)
                all_magics.extend(sub_ir.removed_magics)
                all_paths.update(sub_ir.hardcoded_paths)
                all_data_deps.update(sub_ir.data_dependencies)
                all_gpu.update(sub_ir.gpu_assumptions)
                warnings.extend(f"{rel_path}: {w}" for w in sub_ir.warnings)
                for c in sub_ir.cells:
                    snippet = c.source[:MAX_SINGLE_SOURCE_CHARS]
                    if total_ir_chars + len(snippet) > MAX_TOTAL_IR_CHARS:
                        warnings.append(f"Truncated additional source context after {MAX_TOTAL_IR_CHARS} chars.")
                        break
                    total_ir_chars += len(snippet)
                    cells.append(
                        NotebookCellIR(
                            index=len(cells),
                            cell_type="code",
                            source=f"# File: {rel_path} (cell {c.index})\n{snippet}",
                            stripped_magics=c.stripped_magics,
                            detected_paths=c.detected_paths,
                        )
                    )
            elif lower.endswith(".py"):
                parsed_count += 1
                try:
                    src = data.decode("utf-8")
                except UnicodeDecodeError:
                    warnings.append(f"Skipped non-UTF8 Python file: {rel_path}")
                    continue
                analysis = analyze_code_cell(src)
                all_imports.update(analysis.imports)
                all_functions.update(analysis.functions)
                all_paths.update(analysis.detected_paths)
                all_data_deps.update(analysis.data_dependencies)
                all_gpu.update(analysis.gpu_assumptions)
                snippet = analysis.cleaned_source[:MAX_SINGLE_SOURCE_CHARS]
                if snippet and total_ir_chars + len(snippet) <= MAX_TOTAL_IR_CHARS:
                    total_ir_chars += len(snippet)
                    cells.append(
                        NotebookCellIR(
                            index=len(cells),
                            cell_type="code",
                            source=f"# Module: {rel_path}\n{snippet}",
                            stripped_magics=analysis.stripped_magics,
                            detected_paths=analysis.detected_paths,
                        )
                    )
            elif lower.endswith(".pkl"):
                parsed_count += 1
                pkl_info = inspect_pickle_bytes(data)
                model_globals.update(pkl_info.globals_found)
                all_imports.update(pkl_info.root_modules)
                for fh in pkl_info.feature_names_hint:
                    if fh not in feature_hints:
                        feature_hints.append(fh)
                dest = "models/model.pkl" if "models/model.pkl" not in binary_files else f"models/{Path(rel_path).name}"
                binary_files[dest] = data
                all_data_deps.add(dest)
                warnings.append(f"{rel_path}: statically inspected via pickletools and bundled at {dest}.")
            elif Path(lower).name == "requirements.txt":
                try:
                    reqs = _parse_req_lines(data.decode("utf-8"))
                    all_imports.update(r.lower().replace("-", "_") for r in reqs)
                except UnicodeDecodeError:
                    pass
            elif lower.endswith((".csv", ".parquet", ".json")):
                all_data_deps.add(rel_path)

    if parsed_count == 0 or (not cells and not binary_files):
        raise NotebookIngestionError(
            "Uploaded .zip archive contains no supported .ipynb, .py, or .pkl files."
        )

    if not cells and binary_files:
        cells.append(
            NotebookCellIR(
                index=0,
                cell_type="code",
                source=(
                    f"# Multi-file archive {filename} containing model artifacts: {sorted(binary_files.keys())}\n"
                    f"# Feature hints: {feature_hints[:32]}\n"
                    f"# Globals: {sorted(model_globals)[:40]}\n"
                ),
            )
        )

    sorted_imports = sorted(all_imports)
    frameworks, _ = map_frameworks_and_pins(sorted_imports)
    ir = NotebookIR(
        notebook_name=Path(filename).name or "project.zip",
        nbformat_version="zip-project-1.0",
        cells=cells,
        imports=sorted_imports,
        detected_frameworks=frameworks,
        functions=sorted(all_functions),
        removed_magics=all_magics,
        hardcoded_paths=sorted(all_paths),
        data_dependencies=sorted(all_data_deps),
        gpu_assumptions=sorted(all_gpu),
        warnings=warnings,
        input_type="project_zip",
        model_artifact_path="models/model.pkl" if "models/model.pkl" in binary_files else None,
        model_globals=sorted(model_globals)[:60],
        feature_names_hint=feature_hints[:32],
    )
    return ir, binary_files
