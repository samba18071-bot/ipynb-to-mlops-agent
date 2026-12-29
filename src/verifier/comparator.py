import math
from typing import Any

from src.verifier.schemas import ORDERED_STAGES, StageName, StageResult, ToleranceConfig, VerifierConfig


def _floats_close(a: Any, b: Any, atol: float, rtol: float) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isnan(fa) or math.isnan(fb):
            return False
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return math.isclose(fa, fb, rel_tol=rtol, abs_tol=atol)
    return a == b


def _compare_values_map(
    a_rows: dict[str, list[Any]],
    b_rows: dict[str, list[Any]],
    columns: list[str],
    atol: float,
    rtol: float,
    max_examples: int = 5,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    common_ids = sorted(set(a_rows.keys()) & set(b_rows.keys()))
    for rid in common_ids:
        va = a_rows[rid]
        vb = b_rows[rid]
        row_diffs: dict[str, dict[str, Any]] = {}
        for idx, col in enumerate(columns):
            xa = va[idx] if idx < len(va) else None
            xb = vb[idx] if idx < len(vb) else None
            if not _floats_close(xa, xb, atol=atol, rtol=rtol):
                row_diffs[col] = {"original": xa, "refactored": xb}
        if row_diffs:
            examples.append({"row_id": rid, "diffs": row_diffs})
            if len(examples) >= max_examples:
                break
    return examples


def _compare_dict_numeric(
    a: dict[str, Any],
    b: dict[str, Any],
    atol: float,
    rtol: float,
    prefix: str = "",
) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    keys = sorted(set(a.keys()) | set(b.keys()))
    for k in keys:
        full_key = f"{prefix}.{k}" if prefix else k
        if k not in a or k not in b:
            diffs.append({"key": full_key, "original": a.get(k), "refactored": b.get(k)})
            continue
        va, vb = a[k], b[k]
        if isinstance(va, dict) and isinstance(vb, dict):
            diffs.extend(_compare_dict_numeric(va, vb, atol, rtol, prefix=full_key))
        elif isinstance(va, list) and isinstance(vb, list):
            if len(va) != len(vb):
                diffs.append({"key": full_key, "original_len": len(va), "refactored_len": len(vb)})
            else:
                for i, (xa, xb) in enumerate(zip(va, vb)):
                    if isinstance(xa, list) and isinstance(xb, list):
                        if len(xa) != len(xb) or any(
                            not _floats_close(p, q, atol, rtol) for p, q in zip(xa, xb)
                        ):
                            diffs.append({"key": f"{full_key}[{i}]", "original": xa, "refactored": xb})
                            break
                    elif not _floats_close(xa, xb, atol, rtol):
                        diffs.append({"key": f"{full_key}[{i}]", "original": xa, "refactored": xb})
                        break
        elif not _floats_close(va, vb, atol, rtol):
            diffs.append({"key": full_key, "original": va, "refactored": vb})
    return diffs


def _meta(orig: dict[str, Any], ref: dict[str, Any], stage: StageName) -> tuple[int | None, str | None]:
    cell = (orig.get("stage_cells") or {}).get(stage)
    loc = (ref.get("stage_locations") or {}).get(stage)
    return (int(cell) if cell is not None else None, str(loc) if loc else None)


def _compare_table_stage(
    stage: StageName,
    orig: dict[str, Any],
    ref: dict[str, Any],
    tol: ToleranceConfig,
) -> StageResult:
    a = (orig.get("stages") or {}).get(stage)
    b = (ref.get("stages") or {}).get(stage)
    cell, loc = _meta(orig, ref, stage)
    if a is None or b is None:
        return StageResult(
            stage=stage,
            status="SKIPPED",
            details=f"Stage '{stage}' snapshot missing from one or both runs.",
            notebook_cell=cell,
            refactored_location=loc,
        )

    a_cols = list(a.get("columns") or [])
    b_cols = list(b.get("columns") or [])
    dropped = [c for c in a_cols if c not in b_cols]
    added = [c for c in b_cols if c not in a_cols]
    if dropped or added:
        return StageResult(
            stage=stage,
            status="MISMATCH",
            details=f"Column mismatch (dropped={dropped}, added={added}).",
            diff_summary={"dropped_columns": dropped, "added_columns": added, "shape_orig": a.get("shape"), "shape_ref": b.get("shape")},
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause=(
                f"Feature(s) {dropped} were dropped or renamed in the refactored code."
                if dropped
                else f"Unexpected extra column(s) {added} added during refactoring."
            ),
        )

    a_dtypes = a.get("dtypes") or {}
    b_dtypes = b.get("dtypes") or {}
    dtype_diffs = {c: {"original": a_dtypes.get(c), "refactored": b_dtypes.get(c)} for c in a_cols if a_dtypes.get(c) != b_dtypes.get(c)}

    a_ids = list(a.get("row_ids") or [])
    b_ids = list(b.get("row_ids") or [])
    if set(a_ids) != set(b_ids):
        missing = sorted(set(a_ids) - set(b_ids))[:5]
        extra = sorted(set(b_ids) - set(a_ids))[:5]
        return StageResult(
            stage=stage,
            status="MISMATCH",
            details=f"Row IDs differ (shape {a.get('shape')} vs {b.get('shape')}).",
            diff_summary={"missing_ids": missing, "extra_ids": extra, "shape_orig": a.get("shape"), "shape_ref": b.get("shape")},
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause="Different row filtering, deduplication, or dropna() behavior between original and refactored code.",
        )

    reordered_only = a_ids != b_ids
    a_nulls = a.get("null_counts") or {}
    b_nulls = b.get("null_counts") or {}
    null_diffs = {c: {"original": a_nulls.get(c, 0), "refactored": b_nulls.get(c, 0)} for c in a_cols if a_nulls.get(c, 0) != b_nulls.get(c, 0)}

    a_rows = a.get("rows") or {}
    b_rows = b.get("rows") or {}
    value_examples = _compare_values_map(a_rows, b_rows, a_cols, tol.float_atol, tol.float_rtol)
    # Fast check when full row values weren't sampled differently
    hash_mismatch = (not value_examples) and (a.get("content_hash") != b.get("content_hash"))

    if value_examples or null_diffs or hash_mismatch:
        cause = "Different missing-value imputation or null handling detected." if null_diffs else (
            "Feature transformation values differ on matching row IDs."
        )
        if not null_diffs and any(
            (d.get("original") is None) != (d.get("refactored") is None)
            for ex in value_examples
            for d in ex["diffs"].values()
        ):
            cause = "Different missing-value handling (NaN vs filled value) detected."
        return StageResult(
            stage=stage,
            status="MISMATCH",
            details=(
                f"Values differ at stage '{stage}'"
                + (f" (null count diffs: {null_diffs})" if null_diffs else "")
                + (f" (dtype diffs: {dtype_diffs})" if dtype_diffs else "")
                + (" (content hash mismatch)" if hash_mismatch else "")
                + "."
            ),
            diff_summary={
                "shape_orig": a.get("shape"),
                "shape_ref": b.get("shape"),
                "null_diffs": null_diffs,
                "dtype_diffs": dtype_diffs,
                "reordered": reordered_only,
                "hash_orig": a.get("content_hash"),
                "hash_ref": b.get("content_hash"),
            },
            example_rows=value_examples,
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause=cause,
            reordered_only=False,
        )

    if dtype_diffs:
        return StageResult(
            stage=stage,
            status="MISMATCH",
            details=f"Column dtypes differ: {dtype_diffs}",
            diff_summary={"dtype_diffs": dtype_diffs, "reordered": reordered_only},
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause="Type casting or pandas/numpy dtype conversion changed during refactoring.",
        )

    note = " (row order differed, matched identically by stable row ID)" if reordered_only else ""
    return StageResult(
        stage=stage,
        status="MATCH",
        details=f"Shape {a.get('shape')}, {len(a_cols)} columns, identical content{note}.",
        diff_summary={"shape": a.get("shape"), "reordered": reordered_only, "content_hash": a.get("content_hash")},
        notebook_cell=cell,
        refactored_location=loc,
        reordered_only=reordered_only,
    )


def _compare_split_stage(orig: dict[str, Any], ref: dict[str, Any]) -> StageResult:
    a = (orig.get("stages") or {}).get("split")
    b = (ref.get("stages") or {}).get("split")
    cell, loc = _meta(orig, ref, "split")
    if a is None or b is None:
        return StageResult(stage="split", status="SKIPPED", details="Split snapshot missing.", notebook_cell=cell, refactored_location=loc)

    a_tr, b_tr = list(a.get("train_ids") or []), list(b.get("train_ids") or [])
    a_te, b_te = list(a.get("test_ids") or []), list(b.get("test_ids") or [])
    set_a_tr, set_b_tr = set(a_tr), set(b_tr)
    set_a_te, set_b_te = set(a_te), set(b_te)

    if set_a_tr != set_b_tr or set_a_te != set_b_te:
        a_total = max(len(a_tr) + len(a_te), 1)
        b_total = max(len(b_tr) + len(b_te), 1)
        a_ratio = round(len(a_te) / a_total, 4)
        b_ratio = round(len(b_te) / b_total, 4)
        moved_to_test = sorted(set_a_tr & set_b_te)[:5]
        moved_to_train = sorted(set_a_te & set_b_tr)[:5]
        cause = (
            f"Changed train/test split ratio (test ratio {a_ratio} vs {b_ratio})."
            if abs(a_ratio - b_ratio) > 1e-4
            else "Different random seed, shuffle order, or stratify argument in train_test_split."
        )
        return StageResult(
            stage="split",
            status="MISMATCH",
            details=f"Split membership differs (train {len(a_tr)} vs {len(b_tr)}, test {len(a_te)} vs {len(b_te)}).",
            diff_summary={
                "train_size_orig": len(a_tr),
                "train_size_ref": len(b_tr),
                "test_size_orig": len(a_te),
                "test_size_ref": len(b_te),
                "test_ratio_orig": a_ratio,
                "test_ratio_ref": b_ratio,
                "moved_train_to_test": moved_to_test,
                "moved_test_to_train": moved_to_train,
            },
            example_rows=[{"moved_train_to_test": moved_to_test, "moved_test_to_train": moved_to_train}],
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause=cause,
        )

    reordered = (a_tr != b_tr) or (a_te != b_te)
    note = " (row ordering differed, exact same IDs per split)" if reordered else ""
    return StageResult(
        stage="split",
        status="MATCH",
        details=f"Exact train ({len(a_tr)}) and test ({len(a_te)}) ID membership match{note}.",
        diff_summary={"train_size": len(a_tr), "test_size": len(a_te), "reordered": reordered},
        notebook_cell=cell,
        refactored_location=loc,
        reordered_only=reordered,
    )


def _compare_preprocessing_stage(orig: dict[str, Any], ref: dict[str, Any], tol: ToleranceConfig) -> StageResult:
    a = (orig.get("stages") or {}).get("preprocessing")
    b = (ref.get("stages") or {}).get("preprocessing")
    cell, loc = _meta(orig, ref, "preprocessing")
    if a is None or b is None:
        return StageResult(stage="preprocessing", status="SKIPPED", details="Preprocessing snapshot missing.", notebook_cell=cell, refactored_location=loc)

    a_leak = bool(a.get("fitted_before_split", False))
    b_leak = bool(b.get("fitted_before_split", False))
    a_params = a.get("params") or {}
    b_params = b.get("params") or {}
    param_diffs = _compare_dict_numeric(a_params, b_params, tol.float_atol, tol.float_rtol)
    cls_diff = a.get("class_name") != b.get("class_name")

    if cls_diff or param_diffs or (a_leak != b_leak):
        causes: list[str] = []
        if b_leak and not a_leak:
            causes.append("Data leakage: refactored preprocessor appears to be fitted before train_test_split.")
        elif a_leak and not b_leak:
            causes.append("Original notebook fitted the preprocessor before train_test_split; refactored code fits on train only (fixing leakage changes fitted stats).")
        if cls_diff:
            causes.append(f"Preprocessor class changed ({a.get('class_name')} vs {b.get('class_name')}).")
        if param_diffs and not causes:
            causes.append("Fitted preprocessing statistics (mean_/scale_/etc.) differ — verify fitting uses training data only.")
        return StageResult(
            stage="preprocessing",
            status="MISMATCH",
            details=(
                f"Preprocessing mismatch (class={a.get('class_name')} vs {b.get('class_name')}, "
                f"fitted_before_split={a_leak} vs {b_leak}, {len(param_diffs)} param diff(s))."
            ),
            diff_summary={
                "class_orig": a.get("class_name"),
                "class_ref": b.get("class_name"),
                "fitted_before_split_orig": a_leak,
                "fitted_before_split_ref": b_leak,
                "param_diffs": param_diffs[:10],
            },
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause=" ".join(causes),
        )

    return StageResult(
        stage="preprocessing",
        status="MATCH",
        details=f"{a.get('class_name')} fitted parameters match (fitted_before_split={a_leak}).",
        diff_summary={"class_name": a.get("class_name"), "fitted_before_split": a_leak},
        notebook_cell=cell,
        refactored_location=loc,
    )


def _compare_model_stage(orig: dict[str, Any], ref: dict[str, Any], tol: ToleranceConfig) -> StageResult:
    a = (orig.get("stages") or {}).get("model")
    b = (ref.get("stages") or {}).get("model")
    cell, loc = _meta(orig, ref, "model")
    if a is None or b is None:
        return StageResult(stage="model", status="SKIPPED", details="Model snapshot missing.", notebook_cell=cell, refactored_location=loc)

    cls_diff = a.get("class_name") != b.get("class_name")
    hp_diffs = _compare_dict_numeric(a.get("params") or {}, b.get("params") or {}, tol.float_atol, tol.float_rtol)
    if cls_diff or hp_diffs:
        cause = (
            f"Estimator class changed ({a.get('class_name')} vs {b.get('class_name')})."
            if cls_diff
            else f"Hyperparameter mismatch: {[d['key'] for d in hp_diffs[:5]]}."
        )
        return StageResult(
            stage="model",
            status="MISMATCH",
            details=f"Model definition differs ({len(hp_diffs)} hyperparameter diff(s)).",
            diff_summary={"class_orig": a.get("class_name"), "class_ref": b.get("class_name"), "hyperparam_diffs": hp_diffs[:15]},
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause=cause,
        )

    return StageResult(
        stage="model",
        status="MATCH",
        details=f"{a.get('class_name')} class and hyperparameters match identically.",
        diff_summary={"class_name": a.get("class_name")},
        notebook_cell=cell,
        refactored_location=loc,
    )


def _compare_predictions_stage(
    orig: dict[str, Any],
    ref: dict[str, Any],
    cfg: VerifierConfig,
) -> StageResult:
    a = (orig.get("stages") or {}).get("predictions")
    b = (ref.get("stages") or {}).get("predictions")
    cell, loc = _meta(orig, ref, "predictions")
    if a is None or b is None:
        return StageResult(stage="predictions", status="SKIPPED", details="Predictions snapshot missing.", notebook_cell=cell, refactored_location=loc)

    tol = cfg.tolerances
    a_ids, b_ids = list(a.get("row_ids") or []), list(b.get("row_ids") or [])
    if set(a_ids) != set(b_ids):
        return StageResult(
            stage="predictions",
            status="MISMATCH",
            details=f"Prediction row ID sets differ ({len(a_ids)} vs {len(b_ids)} rows).",
            diff_summary={"missing_ids": sorted(set(a_ids) - set(b_ids))[:5], "extra_ids": sorted(set(b_ids) - set(a_ids))[:5]},
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause="Predictions were evaluated on different test rows.",
        )

    reordered = a_ids != b_ids
    a_map = dict(zip(a_ids, a.get("y_pred") or []))
    b_map = dict(zip(b_ids, b.get("y_pred") or []))
    pred_examples: list[dict[str, Any]] = []
    exact_labels = cfg.task_type == "classification"
    for rid in sorted(a_map.keys()):
        pa, pb = a_map[rid], b_map[rid]
        ok = (pa == pb) if exact_labels else _floats_close(pa, pb, tol.float_atol, tol.float_rtol)
        if not ok:
            pred_examples.append({"row_id": rid, "original_pred": pa, "refactored_pred": pb})
            if len(pred_examples) >= 5:
                break

    a_prob_rows = a.get("y_proba") or {}
    b_prob_rows = b.get("y_proba") or {}
    prob_examples: list[dict[str, Any]] = []
    if a_prob_rows and b_prob_rows:
        for rid in sorted(set(a_prob_rows.keys()) & set(b_prob_rows.keys())):
            va, vb = a_prob_rows[rid], b_prob_rows[rid]
            if len(va) != len(vb) or any(not _floats_close(x, y, tol.prob_atol, tol.float_rtol) for x, y in zip(va, vb)):
                prob_examples.append({"row_id": rid, "original_proba": va, "refactored_proba": vb})
                if len(prob_examples) >= 5:
                    break
    elif bool(a_prob_rows) != bool(b_prob_rows):
        prob_examples.append({"detail": "Probabilities present in only one run."})

    if pred_examples or prob_examples:
        return StageResult(
            stage="predictions",
            status="MISMATCH",
            details=f"Predictions diverge (label_diffs={len(pred_examples)}, prob_diffs={len(prob_examples)}).",
            diff_summary={"reordered": reordered, "label_diff_samples": len(pred_examples), "prob_diff_samples": len(prob_examples)},
            example_rows=(pred_examples or prob_examples)[:5],
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause="Upstream data/split/model difference or floating-point/thread non-determinism altered model outputs.",
        )

    note = " (row order differed, matched by stable row ID)" if reordered else ""
    return StageResult(
        stage="predictions",
        status="MATCH",
        details=f"All {len(a_ids)} predictions" + (" and probabilities" if a_prob_rows else "") + f" match{note}.",
        diff_summary={"count": len(a_ids), "reordered": reordered},
        notebook_cell=cell,
        refactored_location=loc,
        reordered_only=reordered,
    )


def _compare_metrics_stage(orig: dict[str, Any], ref: dict[str, Any], tol: ToleranceConfig) -> StageResult:
    a = (orig.get("stages") or {}).get("metrics")
    b = (ref.get("stages") or {}).get("metrics")
    cell, loc = _meta(orig, ref, "metrics")
    if a is None or b is None:
        return StageResult(stage="metrics", status="SKIPPED", details="Metrics snapshot missing.", notebook_cell=cell, refactored_location=loc)

    diffs = _compare_dict_numeric(a, b, tol.metric_atol, tol.float_rtol)
    if diffs:
        return StageResult(
            stage="metrics",
            status="MISMATCH",
            details=f"Metric mismatch across {len(diffs)} key(s).",
            diff_summary={"metric_diffs": diffs, "original": a, "refactored": b},
            example_rows=diffs[:5],
            notebook_cell=cell,
            refactored_location=loc,
            likely_cause="Metric formula, averaging strategy, or upstream predictions differ.",
        )

    return StageResult(
        stage="metrics",
        status="MATCH",
        details=f"All {len(a)} metrics match within tolerance ({tol.metric_atol}).",
        diff_summary={"metrics": a},
        notebook_cell=cell,
        refactored_location=loc,
    )


def compare_snapshots(
    orig: dict[str, Any],
    ref: dict[str, Any],
    cfg: VerifierConfig,
) -> tuple[str, list[StageResult], StageResult | None]:
    """Compare all 7 stages in order; return (verdict, stage_results, first_divergence)."""
    results: list[StageResult] = [
        _compare_table_stage("loaded_data", orig, ref, cfg.tolerances),
        _compare_table_stage("features", orig, ref, cfg.tolerances),
        _compare_split_stage(orig, ref),
        _compare_preprocessing_stage(orig, ref, cfg.tolerances),
        _compare_model_stage(orig, ref, cfg.tolerances),
        _compare_predictions_stage(orig, ref, cfg),
        _compare_metrics_stage(orig, ref, cfg.tolerances),
    ]
    first_div = next((r for r in results if r.status == "MISMATCH"), None)
    if first_div is not None:
        return ("MISMATCH", results, first_div)
    if all(r.status == "SKIPPED" for r in results):
        return ("INCONCLUSIVE", results, None)
    return ("MATCH", results, None)


def check_determinism(
    run_1: dict[str, Any],
    run_2: dict[str, Any],
    cfg: VerifierConfig,
) -> tuple[bool, StageResult | None]:
    """Compare two runs of the original notebook; flag non-determinism before blaming the refactor."""
    verdict, _, first_div = compare_snapshots(run_1, run_2, cfg)
    if verdict == "MISMATCH":
        return (False, first_div)
    return (True, None)


def ordered_stage_names() -> tuple[StageName, ...]:
    return ORDERED_STAGES
