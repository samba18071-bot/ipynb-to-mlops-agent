import nbformat

from app.schemas import NotebookCellIR, NotebookIR
from src.ingestion.analyzer import analyze_code_cell, map_frameworks_and_pins


class NotebookIngestionError(ValueError):
    """Raised when an uploaded notebook cannot be safely decoded or parsed."""


def parse_notebook_bytes(raw_bytes: bytes, filename: str = "notebook.ipynb") -> NotebookIR:
    """Safely parse a .ipynb payload into NotebookIR without executing any cell."""
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise NotebookIngestionError("Uploaded notebook is not valid UTF-8.") from exc

    try:
        nb = nbformat.reads(text, as_version=4)
    except Exception as exc:
        raise NotebookIngestionError(f"Invalid Jupyter Notebook JSON: {exc}") from exc

    raw_cells = nb.get("cells")
    if not isinstance(raw_cells, list):
        raise NotebookIngestionError("Notebook is missing a valid 'cells' list.")

    cells: list[NotebookCellIR] = []
    all_imports: set[str] = set()
    all_eda_imports: set[str] = set()
    all_functions: set[str] = set()
    all_magics: list[str] = []
    all_paths: set[str] = set()
    all_data_deps: set[str] = set()
    all_gpu: set[str] = set()
    warnings: list[str] = []

    for idx, cell in enumerate(raw_cells):
        if cell.get("cell_type") != "code":
            continue

        # Explicitly ignore cell.outputs and cell.execution_count
        raw_source = cell.get("source", "")
        if isinstance(raw_source, list):
            raw_source = "".join(str(line) for line in raw_source)
        elif not isinstance(raw_source, str):
            continue

        analysis = analyze_code_cell(raw_source)
        if not analysis.cleaned_source and not analysis.stripped_magics:
            continue

        cells.append(
            NotebookCellIR(
                index=idx,
                cell_type="code",
                source=analysis.cleaned_source,
                stripped_magics=analysis.stripped_magics,
                detected_paths=analysis.detected_paths,
            )
        )

        all_imports.update(analysis.imports)
        all_eda_imports.update(analysis.eda_imports)
        all_functions.update(analysis.functions)
        all_magics.extend(analysis.stripped_magics)
        all_paths.update(analysis.detected_paths)
        all_data_deps.update(analysis.data_dependencies)
        all_gpu.update(analysis.gpu_assumptions)

        for colab_line in analysis.colab_usages:
            warnings.append(f"Cell {idx}: Colab-specific call removed: {colab_line}")

    if not cells:
        raise NotebookIngestionError("Uploaded notebook contains no code cells.")

    sorted_imports = sorted(all_imports)
    frameworks, _ = map_frameworks_and_pins(sorted_imports)

    if all_eda_imports:
        warnings.append(
            f"EDA-only plotting/notebook libraries excluded from serving requirements: {', '.join(sorted(all_eda_imports))}"
        )
    if all_paths:
        warnings.append(
            f"Detected hardcoded local/Colab paths: {', '.join(sorted(all_paths))}"
        )
    if all_data_deps:
        warnings.append(
            f"External data dependencies referenced (ensure availability in container): {', '.join(sorted(all_data_deps))}"
        )
    if all_gpu:
        warnings.append(
            f"GPU/CUDA assumptions detected (target container is CPU slim): {', '.join(sorted(all_gpu))}"
        )

    nb_version = f"{nb.get('nbformat', 4)}.{nb.get('nbformat_minor', 0)}"

    return NotebookIR(
        notebook_name=filename,
        nbformat_version=nb_version,
        cells=cells,
        imports=sorted_imports,
        detected_frameworks=frameworks,
        functions=sorted(all_functions),
        removed_magics=all_magics,
        hardcoded_paths=sorted(all_paths),
        data_dependencies=sorted(all_data_deps),
        gpu_assumptions=sorted(all_gpu),
        warnings=warnings,
    )
