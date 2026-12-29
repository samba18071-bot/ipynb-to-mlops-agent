import json
import os
import zipfile
from pathlib import Path
from unittest.mock import patch

import nbformat
import pytest

from src.verifier.cli import main as verifier_cli_main
from src.verifier.comparator import check_determinism, compare_snapshots
from src.verifier.config_suggester import suggest_verifier_config
from src.verifier.reporter import render_html_report, render_json_report
from src.verifier.runner import verify_refactor
from src.verifier.sandbox_runner import check_docker_sandbox, prepare_stage_workspace
from src.verifier.schemas import NotebookMapping, RefactoredMapping, VerifierConfig


def _make_dataset_csv(path: Path) -> None:
    lines = ["row_id,f1,f2,f3,target"]
    for i in range(60):
        f1 = round(i * 0.5 + (i % 5) * 0.2, 3)
        f2 = "" if i % 10 == 0 else str(round((i % 7) * 1.1 - 3.0, 3))
        f3 = round((i % 3) * 2.0 + 0.5, 3)
        target = 1 if (f1 + (0.0 if f2 == "" else float(f2)) + f3) > 16.0 else 0
        lines.append(f"R{i:03d},{f1},{f2},{f3},{target}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_notebook(path: Path, *, nondeterministic: bool = False) -> None:
    nb = nbformat.v4.new_notebook()
    c0 = (
        "import os, numpy as np, pandas as pd\n"
        "from sklearn.model_selection import train_test_split\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "from sklearn.linear_model import LogisticRegression\n"
        "from sklearn.metrics import accuracy_score, f1_score\n"
        "df = pd.read_csv(os.environ['DATA_PATH'])\n"
    )
    c1 = (
        "X = df[['row_id', 'f1', 'f2', 'f3']].copy()\n"
        "X['f2'] = X['f2'].fillna(0.0)\n"
        "y = df['target']\n"
    )
    if nondeterministic:
        c2 = (
            "import os\n"
            "X_train, X_test, y_train, y_test = train_test_split("
            "X, y, test_size=0.25, random_state=int.from_bytes(os.urandom(2), 'big'))\n"
        )
    else:
        c2 = (
            "X_train, X_test, y_train, y_test = train_test_split("
            "X, y, test_size=0.25, random_state=42, stratify=y)\n"
        )
    c3 = (
        "scaler = StandardScaler()\n"
        "feat_cols = ['f1', 'f2', 'f3']\n"
        "X_tr_s = scaler.fit_transform(X_train[feat_cols])\n"
        "X_te_s = scaler.transform(X_test[feat_cols])\n"
        "model = LogisticRegression(C=1.0, max_iter=500, random_state=42)\n"
        "model.fit(X_tr_s, y_train)\n"
    )
    c4 = (
        "y_pred = model.predict(X_te_s)\n"
        "y_proba = model.predict_proba(X_te_s)\n"
        "metrics = {'accuracy': float(accuracy_score(y_test, y_pred)), 'f1': float(f1_score(y_test, y_pred))}\n"
    )
    nb.cells = [nbformat.v4.new_code_cell(c) for c in (c0, c1, c2, c3, c4)]
    nbformat.write(nb, str(path))


def _write_refactored_variant(dest: Path, variant: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    seed_expr = "seed" if variant != "diff_seed" else "99"
    test_size = "0.25" if variant != "diff_ratio" else "0.35"
    impute_val = "0.0" if variant != "diff_impute" else "-1.0"
    feat_cols = "['f1', 'f2', 'f3']" if variant != "dropped_feature" else "['f1', 'f3']"
    model_c = "1.0" if variant != "diff_hyperparam" else "0.1"
    reorder_code = ""
    reorder_return = (
        "    order_te = list(reversed(range(len(X_test))))\n"
        "    return dict(\n"
        "        loaded_data=df.iloc[::-1].reset_index(drop=True),\n"
        "        features=X.iloc[::-1].reset_index(drop=True),\n"
        "        X_train=X_train.iloc[::-1], X_test=X_test.iloc[order_te],\n"
        "        preprocessor=scaler, model=model,\n"
        "        y_pred=y_pred[order_te], y_proba=y_proba[order_te],\n"
        "        metrics={'accuracy': float(accuracy_score(y_test, y_pred)), 'f1': float(f1_score(y_test, y_pred))},\n"
        "    )\n"
        if variant == "reordered_clean"
        else ""
    )
    if variant == "scaler_before_split":
        body = f"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def run_pipeline(dataset_path: str, seed: int = 42):
    df = pd.read_csv(dataset_path)
    X = df[['row_id', 'f1', 'f2', 'f3']].copy()
    X['f2'] = X['f2'].fillna(0.0)
    y = df['target']
    scaler = StandardScaler()
    feat_cols = ['f1', 'f2', 'f3']
    X_all_s = scaler.fit_transform(X[feat_cols])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    X_tr_s = scaler.transform(X_train[feat_cols])
    X_te_s = scaler.transform(X_test[feat_cols])
    model = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
    model.fit(X_tr_s, y_train)
    y_pred = model.predict(X_te_s)
    y_proba = model.predict_proba(X_te_s)
{reorder_return if reorder_return else "    return dict(loaded_data=df, features=X, X_train=X_train, X_test=X_test, preprocessor=scaler, model=model, y_pred=y_pred, y_proba=y_proba, metrics={'accuracy': float(accuracy_score(y_test, y_pred)), 'f1': float(f1_score(y_test, y_pred))})"}
"""
    else:
        feat_select = "['row_id', 'f1', 'f2', 'f3']" if variant != "dropped_feature" else "['row_id', 'f1', 'f3']"
        impute_line = "X['f2'] = X['f2'].fillna(" + impute_val + ")" if variant != "dropped_feature" else ""
        body = f"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

def run_pipeline(dataset_path: str, seed: int = 42):
    df = pd.read_csv(dataset_path)
    {reorder_code}
    X = df[{feat_select}].copy()
    {impute_line}
    y = df['target']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size={test_size}, random_state={seed_expr}, stratify=y)
    scaler = StandardScaler()
    feat_cols = {feat_cols}
    X_tr_s = scaler.fit_transform(X_train[feat_cols])
    X_te_s = scaler.transform(X_test[feat_cols])
    model = LogisticRegression(C={model_c}, max_iter=500, random_state=seed)
    model.fit(X_tr_s, y_train)
    y_pred = model.predict(X_te_s)
    y_proba = model.predict_proba(X_te_s)
{reorder_return if reorder_return else "    return dict(loaded_data=df, features=X, X_train=X_train, X_test=X_test, preprocessor=scaler, model=model, y_pred=y_pred, y_proba=y_proba, metrics={'accuracy': float(accuracy_score(y_test, y_pred)), 'f1': float(f1_score(y_test, y_pred))})"}
"""
    (dest / "pipeline_mod.py").write_text(body.strip() + "\n", encoding="utf-8")


def _sample_config() -> VerifierConfig:
    return VerifierConfig(
        task_type="classification",
        seed=42,
        id_column="row_id",
        target_column="target",
        notebook=NotebookMapping(
            loaded_data="df",
            features="X",
            target="y",
            train_features="X_train",
            test_features="X_test",
            train_target="y_train",
            test_target="y_test",
            preprocessor="scaler",
            model="model",
            predictions="y_pred",
            probabilities="y_proba",
            metrics="metrics",
        ),
        refactored=RefactoredMapping(pipeline_entrypoint="pipeline_mod:run_pipeline"),
    )


def test_comparator_flags_reordering_separately_and_pinpoints_first_stage() -> None:
    cfg = _sample_config()
    orig = {
        "stage_cells": {"loaded_data": 0, "features": 1, "split": 2, "preprocessing": 3, "model": 3, "predictions": 4, "metrics": 4},
        "stages": {
            "loaded_data": {"shape": [2, 2], "columns": ["id", "x"], "dtypes": {"id": "str", "x": "float64"}, "row_ids": ["a", "b"], "null_counts": {"id": 0, "x": 0}, "content_hash": "h1", "rows": {"a": ["a", 1.0], "b": ["b", 2.0]}},
            "features": {"shape": [2, 2], "columns": ["id", "x"], "dtypes": {"id": "str", "x": "float64"}, "row_ids": ["a", "b"], "null_counts": {"id": 0, "x": 0}, "content_hash": "h1", "rows": {"a": ["a", 1.0], "b": ["b", 2.0]}},
            "split": {"train_ids": ["a"], "test_ids": ["b"]},
            "preprocessing": {"class_name": "StandardScaler", "fitted_before_split": False, "params": {"mean_": [1.0]}},
            "model": {"class_name": "LogisticRegression", "params": {"C": 1.0}},
            "predictions": {"row_ids": ["b"], "y_pred": [1], "y_proba": {"b": [0.2, 0.8]}},
            "metrics": {"accuracy": 1.0},
        },
    }
    # Reordered rows -> still MATCH with reordered_only=True
    reordered = json.loads(json.dumps(orig))
    reordered["stages"]["loaded_data"]["row_ids"] = ["b", "a"]
    verdict, stages, first_div = compare_snapshots(orig, reordered, cfg)
    assert verdict == "MATCH"
    assert first_div is None
    assert stages[0].reordered_only is True

    # Non-deterministic check
    nondet = json.loads(json.dumps(orig))
    nondet["stages"]["split"]["train_ids"] = ["b"]
    nondet["stages"]["split"]["test_ids"] = ["a"]
    det, bad = check_determinism(orig, nondet, cfg)
    assert det is False
    assert bad is not None and bad.stage == "split"


def test_sandbox_unavailable_returns_inconclusive_without_host_exec(tmp_path: Path) -> None:
    nb = tmp_path / "nb.ipynb"
    ds = tmp_path / "dataset.csv"
    ref = tmp_path / "ref"
    _make_dataset_csv(ds)
    _make_notebook(nb)
    _write_refactored_variant(ref, "clean")

    with patch("src.verifier.sandbox_runner.check_docker_sandbox", return_value=(False, "Docker unavailable")):
        report = verify_refactor(nb, ref, ds, _sample_config(), out_dir=tmp_path / "out")

    assert report.verdict == "INCONCLUSIVE"
    assert "Docker unavailable" in report.reason
    assert (tmp_path / "out" / "verifier_report.json").exists()
    html = (tmp_path / "out" / "verifier_report.html").read_text(encoding="utf-8")
    assert "INCONCLUSIVE" in html

    # Exit code 2 for INCONCLUSIVE
    with patch("src.verifier.sandbox_runner.check_docker_sandbox", return_value=(False, "Docker unavailable")):
        code = verifier_cli_main(["--notebook", str(nb), "--refactored", str(ref), "--dataset", str(ds), "--out-dir", str(tmp_path / "cli_out")])
    assert code == 2


def test_zip_slip_rejected_and_html_escaped(tmp_path: Path) -> None:
    nb = tmp_path / "nb.ipynb"
    ds = tmp_path / "dataset.csv"
    _make_dataset_csv(ds)
    _make_notebook(nb)
    bad_zip = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.py", "print(1)\n")
    with pytest.raises(ValueError):
        prepare_stage_workspace(tmp_path / "stage", nb, bad_zip, ds, _sample_config())

    # Auto-suggester drafts valid config without executing code
    suggested = suggest_verifier_config(nb)
    assert suggested.notebook.loaded_data == "df"
    assert suggested.notebook.model == "model"

    # HTML escapes hostile strings
    from src.verifier.schemas import VerifierReport
    rep = VerifierReport(verdict="MISMATCH", reason="<script>alert(1)</script>")
    rendered = render_html_report(rep)
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert json.loads(render_json_report(rep))["verdict"] == "MISMATCH"


def test_live_docker_planted_faults_and_clean_refactors(tmp_path: Path) -> None:
    """Real hardened Docker sandbox test covering 2 clean refactors, 6 planted faults, and non-determinism."""
    available, reason = check_docker_sandbox("ipynb-mlops-verifier:local")
    if not available:
        pytest.skip(f"Verifier Docker image not available: {reason}")

    ds = tmp_path / "dataset.csv"
    nb = tmp_path / "original.ipynb"
    nb_nondet = tmp_path / "nondet.ipynb"
    _make_dataset_csv(ds)
    _make_notebook(nb)
    _make_notebook(nb_nondet, nondeterministic=True)
    cfg = _sample_config()

    expectations = [
        ("clean", "MATCH", None),
        ("reordered_clean", "MATCH", None),
        ("diff_seed", "MISMATCH", "split"),
        ("diff_ratio", "MISMATCH", "split"),
        ("scaler_before_split", "MISMATCH", "preprocessing"),
        ("dropped_feature", "MISMATCH", "features"),
        ("diff_hyperparam", "MISMATCH", "model"),
        ("diff_impute", "MISMATCH", "features"),
    ]
    for variant, expected_verdict, expected_stage in expectations:
        ref = tmp_path / f"ref_{variant}"
        _write_refactored_variant(ref, variant)
        report = verify_refactor(nb, ref, ds, cfg, out_dir=tmp_path / f"out_{variant}")
        assert report.verdict == expected_verdict, f"{variant}: got {report.verdict} ({report.reason})"
        if expected_stage:
            assert report.first_divergence is not None, f"{variant}: missing first_divergence"
            assert report.first_divergence.stage == expected_stage, (
                f"{variant}: expected {expected_stage}, got {report.first_divergence.stage}"
            )
            assert report.first_divergence.refactored_location is not None
        if variant == "reordered_clean":
            assert any(s.reordered_only for s in report.stages)

    # Non-deterministic original notebook -> INCONCLUSIVE (must not blame refactor)
    ref_ok = tmp_path / "ref_clean"
    rep_nd = verify_refactor(nb_nondet, ref_ok, ds, cfg)
    assert rep_nd.verdict == "INCONCLUSIVE"
    assert rep_nd.deterministic is False
