import ast
from pathlib import Path
from typing import Any

import nbformat

from src.agent.llm_client import LLMClient
from src.verifier.schemas import NotebookMapping, RefactoredMapping, VerifierConfig


def _extract_assigned_names(source: str) -> set[str]:
    names: set[str] = set()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
                elif isinstance(t, ast.Tuple):
                    for elt in t.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
    return names


def suggest_verifier_config(
    notebook_path: Path,
    refactored_dir: Path | None = None,
    llm_client: LLMClient | None = None,
) -> VerifierConfig:
    """Draft a VerifierConfig from AST/nbformat inspection (never decides pass/fail)."""
    nb = nbformat.read(str(notebook_path), as_version=4)
    assigned: set[str] = set()
    for cell in nb.cells:
        if cell.cell_type == "code":
            cleaned = "\n".join(ln for ln in cell.source.splitlines() if not ln.lstrip().startswith(("%", "!")))
            assigned |= _extract_assigned_names(cleaned)

    def _pick(*candidates: str) -> str | None:
        for c in candidates:
            if c in assigned:
                return c
        return None

    nb_map = NotebookMapping(
        loaded_data=_pick("df", "data", "raw_df"),
        features=_pick("X", "features"),
        target=_pick("y", "target"),
        train_features=_pick("X_train", "x_train"),
        test_features=_pick("X_test", "x_test"),
        train_target=_pick("y_train"),
        test_target=_pick("y_test"),
        preprocessor=_pick("scaler", "preprocessor", "imputer"),
        model=_pick("model", "clf", "reg", "estimator", "pipeline"),
        predictions=_pick("y_pred", "preds", "predictions"),
        probabilities=_pick("y_proba", "proba", "probabilities"),
        metrics=_pick("metrics", "results", "scores"),
    )

    ref_map = RefactoredMapping()
    if refactored_dir and refactored_dir.is_dir():
        funcs: dict[str, str] = {}
        for py in sorted(refactored_dir.rglob("*.py")):
            rel = py.relative_to(refactored_dir)
            if any(p.startswith(".") or p == "__pycache__" or p == "tests" for p in rel.parts):
                continue
            mod = ".".join(rel.with_suffix("").parts)
            try:
                tree = ast.parse(py.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    funcs.setdefault(node.name, f"{mod}:{node.name}")
        ref_map = RefactoredMapping(
            pipeline_entrypoint=funcs.get("run_pipeline"),
            load_data=funcs.get("load_data"),
            build_features=funcs.get("build_features"),
            split_data=funcs.get("split_data"),
            preprocess=funcs.get("preprocess"),
            train_model=funcs.get("train_model"),
            predict=funcs.get("predict"),
            evaluate=funcs.get("evaluate"),
        )

    cfg = VerifierConfig(notebook=nb_map, refactored=ref_map)

    if llm_client is not None:
        try:
            raw: dict[str, Any] = llm_client.generate_json(
                "Return a JSON mapping overriding stage variable names only; do not decide pass/fail.",
                f"Notebook assigned variables: {sorted(assigned)}\nCurrent draft: {cfg.model_dump_json()}",
            )
            if isinstance(raw, dict) and isinstance(raw.get("notebook"), dict):
                merged_nb = {**cfg.notebook.model_dump(), **{k: v for k, v in raw["notebook"].items() if k in cfg.notebook.model_fields}}
                cfg = cfg.model_copy(update={"notebook": NotebookMapping.model_validate(merged_nb)})
        except Exception:
            pass
    return cfg
