import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

from src.verifier.comparator import check_determinism, compare_snapshots
from src.verifier.reporter import render_html_report, render_json_report
from src.verifier.sandbox_runner import stage_and_run_all
from src.verifier.schemas import VerifierConfig, VerifierReport


def load_verifier_config(config_path: Path) -> VerifierConfig:
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() in {".yaml", ".yml"}:
        data = yaml.safe_load(text) or {}
    else:
        data = json.loads(text)
    return VerifierConfig.model_validate(data)


def verify_refactor(
    notebook_path: Path,
    refactored_path: Path,
    dataset_path: Path,
    config: VerifierConfig,
    out_dir: Path | None = None,
) -> VerifierReport:
    """Run isolated two-pass notebook determinism check + refactored comparison."""
    ts = datetime.now(timezone.utc).isoformat()
    cfg_summary = {
        "task_type": config.task_type,
        "seed": config.seed,
        "id_column": config.id_column,
        "sandbox_image": config.sandbox_image,
        "tolerances": config.tolerances.model_dump(),
    }

    available, err_msg, nb_1, nb_2, ref_run = stage_and_run_all(
        notebook_path=notebook_path,
        refactored_path=refactored_path,
        dataset_path=dataset_path,
        cfg=config,
    )
    if not available:
        report = VerifierReport(
            verdict="INCONCLUSIVE",
            deterministic=True,
            reason=err_msg,
            warnings=[err_msg],
            config_summary=cfg_summary,
            generated_at=ts,
        )
    elif nb_1 is None or not nb_1.ok or nb_1.snapshot is None:
        report = VerifierReport(
            verdict="INCONCLUSIVE",
            deterministic=True,
            reason=f"Original notebook run #1 failed in sandbox: {nb_1.error if nb_1 else err_msg}",
            warnings=[err_msg] if err_msg else [],
            config_summary=cfg_summary,
            generated_at=ts,
        )
    elif nb_2 is None or not nb_2.ok or nb_2.snapshot is None:
        report = VerifierReport(
            verdict="INCONCLUSIVE",
            deterministic=True,
            reason=f"Original notebook run #2 failed in sandbox: {nb_2.error if nb_2 else err_msg}",
            warnings=[err_msg] if err_msg else [],
            config_summary=cfg_summary,
            generated_at=ts,
        )
    else:
        deterministic, nondet_stage = check_determinism(nb_1.snapshot, nb_2.snapshot, config)
        if not deterministic:
            report = VerifierReport(
                verdict="INCONCLUSIVE",
                deterministic=False,
                reason=(
                    "Original notebook is non-deterministic across two identical isolated runs"
                    + (f" (diverged at stage '{nondet_stage.stage}')." if nondet_stage else ".")
                ),
                first_divergence=nondet_stage,
                stages=[nondet_stage] if nondet_stage else [],
                warnings=["Fix seeds / random_state in the original notebook before blaming the refactor."],
                config_summary=cfg_summary,
                generated_at=ts,
            )
        elif ref_run is None or not ref_run.ok or ref_run.snapshot is None:
            report = VerifierReport(
                verdict="INCONCLUSIVE",
                deterministic=True,
                reason=f"Refactored code execution failed in sandbox: {ref_run.error if ref_run else err_msg}",
                warnings=[err_msg] if err_msg else [],
                config_summary=cfg_summary,
                generated_at=ts,
            )
        else:
            verdict, stages, first_div = compare_snapshots(nb_1.snapshot, ref_run.snapshot, config)
            warnings: list[str] = []
            for st in stages:
                if st.reordered_only:
                    warnings.append(f"Stage '{st.stage}' had different row order (matched identically by row ID).")
            reason = (
                "All comparable stages match within configured tolerances."
                if verdict == "MATCH"
                else (
                    f"First divergence detected at stage '{first_div.stage}'."
                    if first_div is not None
                    else "No comparable stages were produced."
                )
            )
            report = VerifierReport(
                verdict=verdict,  # type: ignore[arg-type]
                deterministic=True,
                reason=reason,
                stages=stages,
                first_divergence=first_div,
                warnings=warnings,
                config_summary=cfg_summary,
                generated_at=ts,
            )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "verifier_report.json").write_text(render_json_report(report), encoding="utf-8")
        (out_dir / "verifier_report.html").write_text(render_html_report(report), encoding="utf-8")
    return report
