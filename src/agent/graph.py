from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.schemas import DiffReport, NotebookIR
from src.agent.debugger import debug_project_files
from src.agent.judge import judge_generated_project
from src.agent.learnings import load_learnings_rules
from src.agent.llm_client import LLMClient
from src.agent.refactorer import (
    SYSTEM_PROMPT,
    build_repair_prompt,
    build_rewritten_paths,
    filter_safe_llm_files,
    merge_project_files,
    render_template_files,
)
from src.agent.sandbox import run_sandbox_smoke_tests
from src.agent.validator import validate_generated_project
from src.ingestion.parser import parse_notebook_bytes
from src.ingestion.pickle_inspector import parse_pickle_bytes
from src.ingestion.project_inspector import parse_project_zip_bytes
from src.packaging.workspace import create_workspace_zip, write_workspace


class PipelineState(TypedDict, total=False):
    """State passed between LangGraph nodes during notebook-to-MLOps refactoring."""

    job_id: str
    notebook_name: str
    raw_bytes: bytes
    app_name: str
    deploy_targets: list[str]
    max_repair_retries: int
    max_debug_retries: int
    workspaces_dir: str
    enable_sandbox_verify: bool
    sandbox_image: str
    sandbox_timeout_seconds: int
    verifier_dataset_path: str | None
    verifier_config_json: str | None

    ir: NotebookIR
    binary_files: dict[str, bytes]
    infra_files: dict[str, str]
    generated_py: dict[str, str]
    files: dict[str, str]
    inferred_dependencies: list[str]
    rewritten_paths: dict[str, str]

    validation_errors: list[str]
    repair_attempts: int
    debug_attempts: int
    debug_history: list[dict[str, object]]
    judge_approved: bool
    judge_score: float
    judge_feedback: list[str]
    judge_checks: list[dict[str, object]]
    sandbox_executed: bool
    sandbox_passed: bool | None
    sandbox_output: str | None
    warnings: list[str]
    stage_logs: list[str]
    diff_report: DiffReport
    workspace_dir: str
    zip_path: str
    status: str


def build_pipeline_graph(llm_client: LLMClient | None = None):
    """Construct and compile the LangGraph StateGraph for the MLOps pipeline."""

    def ingest_node(state: PipelineState) -> dict:
        name = state.get("notebook_name", "notebook.ipynb")
        binary_files: dict[str, bytes] = {}
        lower_name = name.lower()
        if lower_name.endswith(".pkl"):
            ir = parse_pickle_bytes(state["raw_bytes"], filename=name)
            binary_files["models/model.pkl"] = state["raw_bytes"]
            msg = (
                f"ingest: statically inspected .pkl ({ir.nbformat_version}), "
                f"frameworks={ir.detected_frameworks}, globals={len(ir.model_globals)}"
            )
        elif lower_name.endswith(".zip"):
            ir, binary_files = parse_project_zip_bytes(state["raw_bytes"], filename=name)
            msg = (
                f"ingest: inspected multi-file .zip ({len(ir.cells)} code section(s), "
                f"{len(binary_files)} model artifact(s)), frameworks={ir.detected_frameworks}"
            )
        else:
            ir = parse_notebook_bytes(state["raw_bytes"], filename=name)
            msg = (
                f"ingest: parsed {len(ir.cells)} code cell(s), "
                f"detected frameworks={ir.detected_frameworks}"
            )
        logs = list(state.get("stage_logs", []))
        logs.append(msg)
        return {
            "ir": ir,
            "binary_files": binary_files,
            "warnings": list(ir.warnings),
            "stage_logs": logs,
            "repair_attempts": 0,
            "judge_approved": False,
            "judge_score": 0.0,
            "judge_feedback": [],
            "sandbox_executed": False,
            "sandbox_passed": None,
            "sandbox_output": None,
        }

    def refactor_node(state: PipelineState) -> dict:
        if llm_client is None:
            raise RuntimeError("LLMClient is required to run refactor_node.")

        ir = state["ir"]
        user_prompt = (
            "Refactor the following NotebookIR into the required Python modules.\n\n"
            f"{ir.model_dump_json(exclude_none=True, exclude_defaults=True)}"
        )
        infra_files, inferred_deps = render_template_files(
            ir,
            app_name=state.get("app_name", "mlops-service"),
            deploy_targets=state.get("deploy_targets", ["azure"]),
        )
        raw_py = llm_client.generate_json(SYSTEM_PROMPT + load_learnings_rules(), user_prompt)
        generated_py, rejected = filter_safe_llm_files(raw_py)
        combined = merge_project_files(infra_files, {}, generated_py)

        warnings = list(state.get("warnings", [])) + rejected
        logs = list(state.get("stage_logs", []))
        logs.append(f"refactor: generated {len(combined)} file(s)")
        return {
            "infra_files": infra_files,
            "generated_py": generated_py,
            "files": combined,
            "inferred_dependencies": inferred_deps,
            "rewritten_paths": build_rewritten_paths(ir),
            "warnings": warnings,
            "stage_logs": logs,
        }

    def validate_node(state: PipelineState) -> dict:
        errors = validate_generated_project(state["files"])
        logs = list(state.get("stage_logs", []))
        logs.append(
            f"validate: errors={len(errors)}, repair_attempts={state.get('repair_attempts', 0)}"
        )
        return {
            "validation_errors": errors,
            "stage_logs": logs,
        }

    def repair_node(state: PipelineState) -> dict:
        if llm_client is None:
            raise RuntimeError("LLMClient is required to run repair_node.")

        attempts = state.get("repair_attempts", 0) + 1
        issues = list(state.get("validation_errors", []))
        issues.extend(f"Judge feedback: {item}" for item in state.get("judge_feedback", []))

        repaired_raw = llm_client.generate_json(
            SYSTEM_PROMPT, build_repair_prompt(issues, state["files"])
        )
        repaired_py, rejected = filter_safe_llm_files(repaired_raw)
        previous_py = state.get("generated_py", {})
        merged_py = {**previous_py, **repaired_py}
        combined = merge_project_files(state["infra_files"], previous_py, repaired_py)

        warnings = list(state.get("warnings", [])) + rejected
        logs = list(state.get("stage_logs", []))
        logs.append(f"repair: attempt {attempts} completed")
        return {
            "generated_py": merged_py,
            "files": combined,
            "repair_attempts": attempts,
            "judge_feedback": [],
            "warnings": warnings,
            "stage_logs": logs,
        }

    def judge_node(state: PipelineState) -> dict:
        verdict = judge_generated_project(state["ir"], state["files"])
        logs = list(state.get("stage_logs", []))
        logs.append(
            f"judge: approved={verdict.approved}, score={verdict.score}, "
            f"feedback_count={len(verdict.feedback)}"
        )
        return {
            "judge_approved": verdict.approved,
            "judge_score": verdict.score,
            "judge_feedback": verdict.feedback,
            "judge_checks": verdict.checks,
            "stage_logs": logs,
        }

    def sandbox_node(state: PipelineState) -> dict:
        logs = list(state.get("stage_logs", []))
        if not state.get("enable_sandbox_verify", False):
            logs.append("sandbox: skipped (ENABLE_SANDBOX_VERIFY=false)")
            return {
                "sandbox_executed": False,
                "sandbox_passed": None,
                "sandbox_output": None,
                "stage_logs": logs,
            }

        res = run_sandbox_smoke_tests(
            files=state["files"],
            image=state.get("sandbox_image", "stock-price-mlops-service:verify"),
            timeout_seconds=state.get("sandbox_timeout_seconds", 60),
            binary_files=state.get("binary_files"),
        )
        logs.append(
            f"sandbox: executed={res.executed}, passed={res.passed}"
        )
        debug_history = list(state.get("debug_history", []))
        if res.executed and res.passed and debug_history:
            debug_history[-1] = {**debug_history[-1], "resolved": True}
        return {
            "sandbox_executed": res.executed,
            "sandbox_passed": res.passed if res.executed else None,
            "sandbox_output": res.output,
            "debug_history": debug_history,
            "stage_logs": logs,
        }

    def debug_node(state: PipelineState) -> dict:
        if llm_client is None:
            raise RuntimeError("LLMClient is required to run debug_node.")
        attempts = state.get("debug_attempts", 0) + 1
        result = debug_project_files(
            failure_output=state.get("sandbox_output") or "",
            files=state["files"],
            llm_client=llm_client,
            ir=state.get("ir"),
            infra_files=state.get("infra_files"),
        )
        entry: dict[str, object] = {
            "attempt": attempts,
            "source": "sandbox",
            "error_type": result.diagnosis.error_type,
            "summary": result.diagnosis.summary,
            "failing_files": result.diagnosis.failing_files,
            "patched_files": result.patched_paths,
            "validation_ok": len(result.validation_errors) == 0,
            "judge_ok": result.judge_approved,
            "resolved": False,
        }
        history = [*list(state.get("debug_history", [])), entry]
        warnings = list(state.get("warnings", [])) + result.rejected_warnings
        logs = list(state.get("stage_logs", []))
        logs.append(
            f"debug: attempt {attempts} diagnosed {result.diagnosis.error_type}, "
            f"patched={len(result.patched_paths)} file(s), "
            f"validate_ok={len(result.validation_errors) == 0}, judge_ok={result.judge_approved}"
        )
        updated_py = {
            k: v
            for k, v in result.updated_files.items()
            if k.endswith(".py") and k != "src/mlflow_utils.py"
        }
        return {
            "generated_py": updated_py,
            "files": result.updated_files,
            "validation_errors": result.validation_errors,
            "judge_approved": result.judge_approved,
            "judge_score": result.judge_score,
            "judge_feedback": result.judge_feedback,
            "judge_checks": result.judge_checks,
            "debug_attempts": attempts,
            "debug_history": history,
            "warnings": warnings,
            "stage_logs": logs,
        }

    def package_node(state: PipelineState) -> dict:
        errors = state.get("validation_errors", [])
        attempts = state.get("repair_attempts", 0)
        judge_approved = state.get("judge_approved", False)
        judge_score = state.get("judge_score", 0.0)
        judge_feedback = list(state.get("judge_feedback", []))
        sandbox_executed = state.get("sandbox_executed", False)
        sandbox_passed = state.get("sandbox_passed")
        sandbox_output = state.get("sandbox_output")

        warnings = list(state.get("warnings", []))
        if errors:
            warnings.extend(
                f"Validation error after {attempts} repair(s): {e}" for e in errors
            )
        if not judge_approved and judge_feedback:
            warnings.extend(f"Judge concern: {item}" for item in judge_feedback)
        if sandbox_executed and sandbox_passed is False:
            warnings.append(f"Sandbox smoke tests failed: {sandbox_output or 'unknown error'}")

        validation_passed = len(errors) == 0
        sandbox_ok = (not sandbox_executed) or (sandbox_passed is True)
        status = (
            "completed"
            if (validation_passed and judge_approved and sandbox_ok)
            else "completed_with_warnings"
        )

        logs = list(state.get("stage_logs", []))
        verifier_verdict: str | None = None
        verifier_first_div: str | None = None
        verifier_report_url: str | None = None
        ds_path_raw = state.get("verifier_dataset_path")
        if ds_path_raw and state["notebook_name"].lower().endswith(".ipynb"):
            try:
                import json as _json
                from src.verifier.config_suggester import suggest_verifier_config
                from src.verifier.runner import verify_refactor
                from src.verifier.schemas import VerifierConfig

                ws_root_v = Path(state["workspaces_dir"])
                v_dir = ws_root_v / state["job_id"] / "verifier"
                v_dir.mkdir(parents=True, exist_ok=True)
                nb_tmp = v_dir / "original.ipynb"
                nb_tmp.write_bytes(state["raw_bytes"])
                if state.get("verifier_config_json"):
                    v_cfg = VerifierConfig.model_validate(_json.loads(state["verifier_config_json"] or "{}"))
                else:
                    v_cfg = suggest_verifier_config(nb_tmp, ws_root_v / state["job_id"] / "repo")
                v_rep = verify_refactor(
                    notebook_path=nb_tmp,
                    refactored_path=ws_root_v / state["job_id"] / "repo",
                    dataset_path=Path(ds_path_raw),
                    config=v_cfg,
                    out_dir=v_dir,
                )
                verifier_verdict = v_rep.verdict
                verifier_first_div = v_rep.first_divergence.stage if v_rep.first_divergence else None
                verifier_report_url = f"/api/v1/pipeline/verify/{state['job_id']}/report?format=html"
                logs.append(f"verify: refactor verifier verdict={v_rep.verdict} ({v_rep.reason})")
            except Exception as exc:
                verifier_verdict = "INCONCLUSIVE"
                logs.append(f"verify: skipped ({type(exc).__name__})")

        logs.append(f"package: wrote workspace and zip archive (status={status})")

        diff_report = DiffReport(
            job_id=state["job_id"],
            removed_magics=state["ir"].removed_magics,
            rewritten_paths=state.get("rewritten_paths", {}),
            inferred_dependencies=state.get("inferred_dependencies", []),
            warnings=warnings,
            repair_attempts=attempts,
            debug_attempts=state.get("debug_attempts", 0),
            debug_history=list(state.get("debug_history", [])),
            validation_passed=validation_passed,
            judge_approved=judge_approved,
            judge_score=judge_score,
            judge_feedback=judge_feedback,
            judge_checks=list(state.get("judge_checks", [])),
            sandbox_executed=sandbox_executed,
            sandbox_passed=sandbox_passed,
            sandbox_output=sandbox_output,
            verifier_verdict=verifier_verdict,
            verifier_first_divergence=verifier_first_div,
            verifier_report_url=verifier_report_url,
        )

        ws_root = Path(state["workspaces_dir"])
        job_dir = write_workspace(
            workspaces_dir=ws_root,
            job_id=state["job_id"],
            files=state["files"],
            diff_report=diff_report,
            stage_logs=logs,
            status=status,
            binary_files=state.get("binary_files"),
        )
        zip_path = create_workspace_zip(ws_root, state["job_id"])

        return {
            "warnings": warnings,
            "diff_report": diff_report,
            "stage_logs": logs,
            "workspace_dir": str(job_dir),
            "zip_path": str(zip_path),
            "status": status,
        }

    def route_after_validation(state: PipelineState) -> Literal["repair", "judge"]:
        if (
            state.get("validation_errors")
            and state.get("repair_attempts", 0) < state.get("max_repair_retries", 3)
        ):
            return "repair"
        return "judge"

    def route_after_judge(state: PipelineState) -> Literal["repair", "sandbox"]:
        if (
            not state.get("judge_approved", False)
            and state.get("repair_attempts", 0) < state.get("max_repair_retries", 3)
        ):
            return "repair"
        return "sandbox"

    def route_after_sandbox(state: PipelineState) -> Literal["debug", "package"]:
        if (
            state.get("sandbox_executed", False)
            and state.get("sandbox_passed") is False
            and llm_client is not None
            and state.get("debug_attempts", 0) < state.get("max_debug_retries", 2)
        ):
            return "debug"
        return "package"

    builder = StateGraph(PipelineState)
    builder.add_node("ingest", ingest_node)
    builder.add_node("refactor", refactor_node)
    builder.add_node("validate", validate_node)
    builder.add_node("repair", repair_node)
    builder.add_node("judge", judge_node)
    builder.add_node("sandbox", sandbox_node)
    builder.add_node("debug", debug_node)
    builder.add_node("package", package_node)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "refactor")
    builder.add_edge("refactor", "validate")
    builder.add_conditional_edges(
        "validate",
        route_after_validation,
        {"repair": "repair", "judge": "judge"},
    )
    builder.add_conditional_edges(
        "judge",
        route_after_judge,
        {"repair": "repair", "sandbox": "sandbox"},
    )
    builder.add_edge("repair", "validate")
    builder.add_conditional_edges(
        "sandbox",
        route_after_sandbox,
        {"debug": "debug", "package": "package"},
    )
    builder.add_edge("debug", "sandbox")
    builder.add_edge("package", END)

    return builder.compile()


def get_pipeline_mermaid() -> str:
    """Return the Mermaid flowchart generated by graph.compile().get_graph()."""
    compiled = build_pipeline_graph(llm_client=None)
    return compiled.get_graph().draw_mermaid()
