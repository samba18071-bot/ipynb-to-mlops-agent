"""Isolated container harness executed strictly inside Dockerfile.verifier (never on host)."""

import ast
import hashlib
import importlib
import inspect
import json
import os
import random
import sys
import traceback
from pathlib import Path
from typing import Any

START_MARKER = "===VERIFIER_SNAPSHOT_START==="
END_MARKER = "===VERIFIER_SNAPSHOT_END==="


def _set_deterministic(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["XGBOOST_NUM_THREADS"] = "1"
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass


def _json_scalar(val: Any) -> Any:
    import math

    if val is None or isinstance(val, (bool, str, int)):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        return val
    if hasattr(val, "item"):
        try:
            return _json_scalar(val.item())
        except Exception:
            pass
    if isinstance(val, (list, tuple)):
        return [_json_scalar(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_scalar(v) for k, v in val.items()}
    return str(val)


def _row_ids_from_obj(obj: Any, id_column: str | None = None) -> list[str]:
    import pandas as pd

    if isinstance(obj, pd.DataFrame):
        if id_column and id_column in obj.columns:
            return [str(x) for x in obj[id_column].tolist()]
        return [str(x) for x in obj.index.tolist()]
    if isinstance(obj, pd.Series):
        return [str(x) for x in obj.index.tolist()]
    if hasattr(obj, "shape"):
        return [str(i) for i in range(int(obj.shape[0]))]
    if isinstance(obj, (list, tuple)):
        return [str(i) for i in range(len(obj))]
    return []


def _serialize_table(obj: Any, id_column: str | None = None, sample_limit: int = 500) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    if isinstance(obj, pd.DataFrame):
        df = obj
    elif isinstance(obj, np.ndarray):
        arr = obj if obj.ndim == 2 else obj.reshape(-1, 1)
        df = pd.DataFrame(arr, columns=[f"col_{i}" for i in range(arr.shape[1])])
    elif isinstance(obj, pd.Series):
        df = obj.to_frame(name=str(obj.name or "col_0"))
    else:
        return {"shape": [0, 0], "columns": [], "dtypes": {}, "row_ids": [], "null_counts": {}, "content_hash": "", "rows": {}}

    cols = [str(c) for c in df.columns.tolist()]
    row_ids = _row_ids_from_obj(df, id_column=id_column)
    dtypes = {str(c): str(df[c].dtype) for c in df.columns}
    null_counts = {str(c): int(df[c].isna().sum()) for c in df.columns}

    # Build order-independent content hash keyed by stable row ID.
    canonical_pairs: list[tuple[str, list[Any]]] = []
    rows_map: dict[str, list[Any]] = {}
    values = df.to_numpy(dtype=object)
    for i, rid in enumerate(row_ids):
        row_vals = [_json_scalar(None if (pd.isna(v) if not isinstance(v, (list, dict)) else False) else v) for v in values[i]]
        canonical_pairs.append((rid, row_vals))
        if i < sample_limit:
            rows_map[rid] = row_vals
    canonical_pairs.sort(key=lambda item: item[0])
    digest = hashlib.sha256(json.dumps(canonical_pairs, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]

    return {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": cols,
        "dtypes": dtypes,
        "row_ids": row_ids,
        "null_counts": null_counts,
        "content_hash": digest,
        "rows": rows_map,
    }


def _extract_fitted_params(estimator: Any) -> dict[str, Any]:
    if estimator is None:
        return {}
    # If wrapped in an sklearn Pipeline, capture every step's fitted attributes.
    if hasattr(estimator, "named_steps"):
        out: dict[str, Any] = {}
        for step_name, step_obj in estimator.named_steps.items():
            sub = _extract_fitted_params(step_obj)
            if sub:
                out[step_name] = sub
        return out
    params: dict[str, Any] = {}
    for attr in ("mean_", "scale_", "var_", "n_features_in_", "statistics_", "data_min_", "data_max_", "center_", "n_samples_seen_"):
        if hasattr(estimator, attr):
            raw = getattr(estimator, attr)
            if hasattr(raw, "tolist"):
                params[attr] = _json_scalar(raw.tolist())
            else:
                params[attr] = _json_scalar(raw)
    return params


def _extract_model_info(model: Any) -> dict[str, Any]:
    if model is None:
        return {"class_name": "", "params": {}}
    # Unwrap final estimator if a Pipeline was passed.
    est = model
    if hasattr(model, "steps") and model.steps:
        est = model.steps[-1][1]
    cls_name = f"{est.__class__.__module__}.{est.__class__.__name__}"
    raw_params: dict[str, Any] = {}
    if hasattr(est, "get_params"):
        for k, v in est.get_params(deep=False).items():
            if k in {"n_jobs", "verbosity", "verbose"}:
                continue
            raw_params[k] = _json_scalar(v)
    return {"class_name": cls_name, "params": raw_params}


def _detect_fit_before_split_ast(source: str) -> bool:
    """Detect whether a preprocessor/scaler .fit/.fit_transform appears before train_test_split."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    split_line: int | None = None
    fit_lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "train_test_split":
                if split_line is None or node.lineno < split_line:
                    split_line = node.lineno
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "train_test_split":
                if split_line is None or node.lineno < split_line:
                    split_line = node.lineno
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {"fit", "fit_transform"}:
                target_name = ast.unparse(node.func.value).lower() if hasattr(ast, "unparse") else ""
                if any(tok in target_name for tok in ("scaler", "imputer", "encoder", "prep", "transform", "tfidf", "normalizer")):
                    fit_lines.append(node.lineno)
    if split_line is None or not fit_lines:
        return False
    return any(fl < split_line for fl in fit_lines)


def _strip_magics(src: str) -> str:
    lines: list[str] = []
    for ln in src.splitlines():
        s = ln.lstrip()
        if s.startswith("%") or s.startswith("!"):
            continue
        lines.append(ln)
    return "\n".join(lines)


def _serialize_predictions(
    y_pred: Any,
    y_proba: Any,
    test_ids: list[str],
    sample_limit: int = 500,
) -> dict[str, Any]:
    pred_list = _json_scalar(y_pred.tolist() if hasattr(y_proba if False else y_pred, "tolist") else list(y_pred))
    ids = test_ids if len(test_ids) == len(pred_list) else [str(i) for i in range(len(pred_list))]
    prob_map: dict[str, list[Any]] = {}
    if y_proba is not None:
        raw_p = y_proba.tolist() if hasattr(y_proba, "tolist") else list(y_proba)
        for i, rid in enumerate(ids[:sample_limit]):
            if i < len(raw_p):
                prob_map[rid] = _json_scalar(raw_p[i]) if isinstance(raw_p[i], list) else [_json_scalar(raw_p[i])]
    return {"row_ids": ids, "y_pred": pred_list, "y_proba": prob_map}


def _run_notebook(workspace: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    import nbformat

    seed = int(cfg.get("seed", 42))
    _set_deterministic(seed)
    nb_cfg = cfg.get("notebook") or {}
    id_col = cfg.get("id_column")
    dataset_path = workspace / str(cfg.get("dataset_filename", "dataset.csv"))
    env_var = str(nb_cfg.get("dataset_env_var") or "DATA_PATH")
    os.environ[env_var] = str(dataset_path)

    nb_path = workspace / "original.ipynb"
    nb = nbformat.read(str(nb_path), as_version=4)

    ns: dict[str, Any] = {"__name__": "__main__", "DATA_PATH": str(dataset_path)}
    stage_cells: dict[str, int] = {}
    combined_source_parts: list[str] = []
    tracked_vars = {
        "loaded_data": nb_cfg.get("loaded_data"),
        "features": nb_cfg.get("features"),
        "split": nb_cfg.get("train_features"),
        "preprocessing": nb_cfg.get("preprocessor"),
        "model": nb_cfg.get("model"),
        "predictions": nb_cfg.get("predictions"),
        "metrics": nb_cfg.get("metrics"),
    }

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        code = _strip_magics(cell.source)
        if not code.strip():
            continue
        # Record combined source with line markers via blank padding to track AST order accurately
        combined_source_parts.append(code)
        exec(compile(code, f"<cell-{idx}>", "exec"), ns, ns)  # nosec B102 - runs strictly inside isolated no-network container
        for st, var_name in tracked_vars.items():
            if var_name and var_name in ns and st not in stage_cells:
                stage_cells[st] = idx

    combined_src = "\n".join(combined_source_parts)
    fit_before_split = _detect_fit_before_split_ast(combined_src)

    stages: dict[str, Any] = {}
    if nb_cfg.get("loaded_data") and nb_cfg["loaded_data"] in ns:
        stages["loaded_data"] = _serialize_table(ns[nb_cfg["loaded_data"]], id_column=id_col)
    if nb_cfg.get("features") and nb_cfg["features"] in ns:
        stages["features"] = _serialize_table(ns[nb_cfg["features"]], id_column=id_col)

    x_tr = ns.get(nb_cfg.get("train_features") or "")
    x_te = ns.get(nb_cfg.get("test_features") or "")
    test_ids: list[str] = []
    if x_tr is not None and x_te is not None:
        train_ids = _row_ids_from_obj(x_tr, id_column=id_col)
        test_ids = _row_ids_from_obj(x_te, id_column=id_col)
        stages["split"] = {"train_ids": train_ids, "test_ids": test_ids}

    prep_obj = ns.get(nb_cfg.get("preprocessor") or "")
    if prep_obj is not None:
        stages["preprocessing"] = {
            "class_name": f"{prep_obj.__class__.__module__}.{prep_obj.__class__.__name__}",
            "fitted_before_split": fit_before_split,
            "params": _extract_fitted_params(prep_obj),
        }

    model_obj = ns.get(nb_cfg.get("model") or "")
    if model_obj is not None:
        stages["model"] = _extract_model_info(model_obj)

    y_pred = ns.get(nb_cfg.get("predictions") or "")
    y_proba = ns.get(nb_cfg.get("probabilities") or "")
    if y_pred is not None:
        stages["predictions"] = _serialize_predictions(y_pred, y_proba, test_ids)

    metrics_obj = ns.get(nb_cfg.get("metrics") or "")
    if isinstance(metrics_obj, dict):
        stages["metrics"] = {str(k): _json_scalar(v) for k, v in metrics_obj.items()}

    return {"mode": "notebook", "stages": stages, "stage_cells": stage_cells, "stage_locations": {}}


def _resolve_callable(spec: str, repo_dir: Path) -> tuple[Any, str]:
    mod_name, func_name = spec.split(":", 1)
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name)
    loc = spec
    try:
        src_file = inspect.getsourcefile(fn)
        _, start_line = inspect.getsourcelines(fn)
        if src_file:
            rel = Path(src_file).resolve().relative_to(repo_dir.resolve()).as_posix()
            loc = f"{rel}:{start_line}"
    except Exception:
        pass
    return fn, loc


def _run_refactored(workspace: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    seed = int(cfg.get("seed", 42))
    _set_deterministic(seed)
    ref_cfg = cfg.get("refactored") or {}
    id_col = cfg.get("id_column")
    repo_dir = workspace / "refactored"
    dataset_path = str(workspace / str(cfg.get("dataset_filename", "dataset.csv")))
    os.environ["DATA_PATH"] = dataset_path

    # Scan refactored python files for fit-before-split leakage pattern.
    fit_before_split = False
    for py_file in sorted(repo_dir.rglob("*.py")):
        try:
            if _detect_fit_before_split_ast(py_file.read_text(encoding="utf-8")):
                fit_before_split = True
                break
        except Exception:
            continue

    stages: dict[str, Any] = {}
    stage_locations: dict[str, str] = {}

    if ref_cfg.get("pipeline_entrypoint"):
        entry_fn, loc = _resolve_callable(ref_cfg["pipeline_entrypoint"], repo_dir)
        out = entry_fn(dataset_path, seed=seed)
        for st in ("loaded_data", "features", "split", "preprocessing", "model", "predictions", "metrics"):
            stage_locations[st] = loc
        if "loaded_data" in out:
            stages["loaded_data"] = _serialize_table(out["loaded_data"], id_column=id_col)
        if "features" in out:
            stages["features"] = _serialize_table(out["features"], id_column=id_col)
        x_tr, x_te = out.get("X_train"), out.get("X_test")
        test_ids: list[str] = []
        if x_tr is not None and x_te is not None:
            test_ids = _row_ids_from_obj(x_te, id_column=id_col)
            stages["split"] = {"train_ids": _row_ids_from_obj(x_tr, id_column=id_col), "test_ids": test_ids}
        if out.get("preprocessor") is not None:
            prep_obj = out["preprocessor"]
            stages["preprocessing"] = {
                "class_name": f"{prep_obj.__class__.__module__}.{prep_obj.__class__.__name__}",
                "fitted_before_split": bool(out.get("fitted_before_split", fit_before_split)),
                "params": _extract_fitted_params(prep_obj),
            }
        if out.get("model") is not None:
            stages["model"] = _extract_model_info(out["model"])
        if out.get("y_pred") is not None:
            stages["predictions"] = _serialize_predictions(out["y_pred"], out.get("y_proba"), test_ids)
        if isinstance(out.get("metrics"), dict):
            stages["metrics"] = {str(k): _json_scalar(v) for k, v in out["metrics"].items()}
        return {"mode": "refactored", "stages": stages, "stage_cells": {}, "stage_locations": stage_locations}

    # Stage-by-stage mapped callables
    df = None
    X, y = None, None
    X_train = X_test = y_train = y_test = None
    prep = None
    model = None
    y_pred = y_proba = None
    test_ids = []

    if ref_cfg.get("load_data"):
        fn, loc = _resolve_callable(ref_cfg["load_data"], repo_dir)
        stage_locations["loaded_data"] = loc
        df = fn(dataset_path)
        stages["loaded_data"] = _serialize_table(df, id_column=id_col)

    if ref_cfg.get("build_features") and df is not None:
        fn, loc = _resolve_callable(ref_cfg["build_features"], repo_dir)
        stage_locations["features"] = loc
        res = fn(df)
        if isinstance(res, tuple) and len(res) == 2:
            X, y = res
        else:
            X = res
        stages["features"] = _serialize_table(X, id_column=id_col)

    if ref_cfg.get("split_data") and X is not None:
        fn, loc = _resolve_callable(ref_cfg["split_data"], repo_dir)
        stage_locations["split"] = loc
        X_train, X_test, y_train, y_test = fn(X, y, seed=seed)
        test_ids = _row_ids_from_obj(X_test, id_column=id_col)
        stages["split"] = {"train_ids": _row_ids_from_obj(X_train, id_column=id_col), "test_ids": test_ids}

    if ref_cfg.get("preprocess") and X_train is not None and X_test is not None:
        fn, loc = _resolve_callable(ref_cfg["preprocess"], repo_dir)
        stage_locations["preprocessing"] = loc
        out = fn(X_train, X_test)
        if isinstance(out, tuple) and len(out) == 3:
            X_train, X_test, prep = out
        else:
            prep = out
        stages["preprocessing"] = {
            "class_name": f"{prep.__class__.__module__}.{prep.__class__.__name__}",
            "fitted_before_split": fit_before_split,
            "params": _extract_fitted_params(prep),
        }

    if ref_cfg.get("train_model") and X_train is not None and y_train is not None:
        fn, loc = _resolve_callable(ref_cfg["train_model"], repo_dir)
        stage_locations["model"] = loc
        model = fn(X_train, y_train, seed=seed)
        stages["model"] = _extract_model_info(model)

    if ref_cfg.get("predict") and model is not None and X_test is not None:
        fn, loc = _resolve_callable(ref_cfg["predict"], repo_dir)
        stage_locations["predictions"] = loc
        out = fn(model, X_test)
        if isinstance(out, tuple) and len(out) == 2:
            y_pred, y_proba = out
        else:
            y_pred = out
        stages["predictions"] = _serialize_predictions(y_pred, y_proba, test_ids)

    if ref_cfg.get("evaluate") and y_test is not None and y_pred is not None:
        fn, loc = _resolve_callable(ref_cfg["evaluate"], repo_dir)
        stage_locations["metrics"] = loc
        metrics = fn(y_test, y_pred)
        if isinstance(metrics, dict):
            stages["metrics"] = {str(k): _json_scalar(v) for k, v in metrics.items()}

    return {"mode": "refactored", "stages": stages, "stage_cells": {}, "stage_locations": stage_locations}


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    workspace = Path("/workspace")
    cfg = json.loads((workspace / "config.json").read_text(encoding="utf-8"))
    try:
        if mode == "notebook":
            snap = _run_notebook(workspace, cfg)
        elif mode == "refactored":
            snap = _run_refactored(workspace, cfg)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")
        payload = {"ok": True, "snapshot": snap}
    except Exception as exc:
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]}
    print(START_MARKER)
    print(json.dumps(payload, default=str))
    print(END_MARKER)
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
