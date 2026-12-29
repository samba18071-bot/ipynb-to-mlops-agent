from pathlib import Path
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.schemas import DiffReport, NotebookCellIR, NotebookIR
from src.agent.debugger import debug_project_files
from src.agent.learnings import load_learnings_rules
from src.agent.llm_client import LLMClient
from src.agent.llmops_judge import judge_generated_llmops_project
from src.agent.llmops_refactorer import (
    LLMOPS_SYSTEM_PROMPT,
    build_llmops_repair_prompt,
    filter_safe_llmops_files,
    render_llmops_template_files,
)
from src.agent.refactorer import build_rewritten_paths, merge_project_files
from src.agent.sandbox import run_sandbox_smoke_tests
from src.agent.validator import validate_generated_project
from src.ingestion.parser import parse_notebook_bytes
from src.ingestion.pickle_inspector import parse_pickle_bytes
from src.ingestion.project_inspector import parse_project_zip_bytes
from src.packaging.workspace import create_workspace_zip, write_workspace

LLMOPS_REQUIRED_PY = (
    "src/llm_app.py",
    "src/guardrails.py",
    "src/llm_observability.py",
    "evals/eval_suite.py",
    "app/main.py",
    "tests/test_smoke.py",
)


class LLMOpsState(TypedDict, total=False):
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


def _parse_py_as_ir(raw_bytes: bytes, filename: str) -> NotebookIR:
    source = raw_bytes.decode("utf-8", errors="replace")
    return NotebookIR(
        notebook_name=filename,
        nbformat_version="4.5",
        input_type="python",
        cells=[NotebookCellIR(index=0, cell_type="code", source=source)],
    )


def build_llmops_graph(llm_client: LLMClient | None = None):
    """Construct and compile the dedicated LangGraph StateGraph for the LLMOps pipeline."""

    def ingest_node(state: LLMOpsState) -> dict:
        name = state.get("notebook_name", "app.ipynb")
        binary_files: dict[str, bytes] = {}
        lower = name.lower()
        if lower.endswith(".pkl"):
            ir = parse_pickle_bytes(state["raw_bytes"], filename=name)
            binary_files["models/model.pkl"] = state["raw_bytes"]
        elif lower.endswith(".zip"):
            ir, binary_files = parse_project_zip_bytes(state["raw_bytes"], filename=name)
        elif lower.endswith(".py"):
            ir = _parse_py_as_ir(state["raw_bytes"], filename=name)
        else:
            ir = parse_notebook_bytes(state["raw_bytes"], filename=name)

        logs = list(state.get("stage_logs", []))
        logs.append(f"ingest: [LLMOps] parsed {name} ({len(ir.cells)} cell(s), warnings={len(ir.warnings)})")
        return {"ir": ir, "binary_files": binary_files, "warnings": list(ir.warnings), "stage_logs": logs}

    def llmops_refactor_node(state: LLMOpsState) -> dict:
        if llm_client is None:
            raise RuntimeError("LLMClient is required to run llmops_refactor_node.")
        ir = state["ir"]
        infra_files, req_lines = render_llmops_template_files(
            ir=ir,
            app_name=state.get("app_name", "llmops-service"),
            deploy_targets=state.get("deploy_targets", ["azure"]),
        )
        user_prompt = (
            "Refactor the following NotebookIR into a production LLMOps service "
            "(prompt registry, guardrails, observability, and eval-gated CI/CD).\n\n"
            f"{ir.model_dump_json(exclude_none=True, exclude_defaults=True)}"
        )
        raw_llm = llm_client.generate_json(LLMOPS_SYSTEM_PROMPT + load_learnings_rules(), user_prompt)
        llm_py, rejected = filter_safe_llmops_files(raw_llm)
        combined = merge_project_files(infra_files, {}, llm_py)
        logs = list(state.get("stage_logs", []))
        logs.append(f"refactor: [LLMOps] generated {len(llm_py)} module(s) + {len(infra_files)} governance/monitor template(s)")
        return {
            "infra_files": infra_files,
            "generated_py": llm_py,
            "files": combined,
            "inferred_dependencies": req_lines,
            "rewritten_paths": build_rewritten_paths(ir),
            "warnings": list(state.get("warnings", [])) + rejected,
            "repair_attempts": 0,
            "debug_attempts": 0,
            "debug_history": [],
            "stage_logs": logs,
        }

    def validate_node(state: LLMOpsState) -> dict:
        errors = validate_generated_project(state["files"], required_files=LLMOPS_REQUIRED_PY)
        logs = list(state.get("stage_logs", []))
        logs.append(f"validate: [LLMOps] errors={len(errors)}, repair_attempts={state.get('repair_attempts', 0)}")
        return {"validation_errors": errors, "stage_logs": logs}

    def repair_node(state: LLMOpsState) -> dict:
        if llm_client is None:
            raise RuntimeError("LLMClient is required to run repair_node.")
        attempts = state.get("repair_attempts", 0) + 1
        issues = list(state.get("validation_errors", []))
        issues.extend(f"Judge feedback: {i}" for i in state.get("judge_feedback", []))
        raw = llm_client.generate_json(
            LLMOPS_SYSTEM_PROMPT, build_llmops_repair_prompt(issues, state["files"])
        )
        repaired_py, rejected = filter_safe_llmops_files(raw)
        prev_py = state.get("generated_py", {})
        merged_py = {**prev_py, **repaired_py}
        combined = merge_project_files(state["infra_files"], prev_py, repaired_py)
        logs = list(state.get("stage_logs", []))
        logs.append(f"repair: [LLMOps] attempt {attempts} completed")
        return {
            "generated_py": merged_py,
            "files": combined,
            "repair_attempts": attempts,
            "judge_feedback": [],
            "warnings": list(state.get("warnings", [])) + rejected,
            "stage_logs": logs,
        }

    def llmops_judge_node(state: LLMOpsState) -> dict:
        verdict = judge_generated_llmops_project(state["ir"], state["files"])
        logs = list(state.get("stage_logs", []))
        logs.append(f"judge: [LLMOps] approved={verdict.approved}, score={verdict.score}, feedback_count={len(verdict.feedback)}")
        return {
            "judge_approved": verdict.approved,
            "judge_score": verdict.score,
            "judge_feedback": verdict.feedback,
            "judge_checks": verdict.checks,
            "stage_logs": logs,
        }

    def sandbox_node(state: LLMOpsState) -> dict:
        logs = list(state.get("stage_logs", []))
        if not state.get("enable_sandbox_verify", False):
            logs.append("sandbox: [LLMOps] skipped (ENABLE_SANDBOX_VERIFY=false)")
            return {"sandbox_executed": False, "sandbox_passed": None, "sandbox_output": None, "stage_logs": logs}
        res = run_sandbox_smoke_tests(
            files=state["files"],
            image=state.get("sandbox_image", "stock-price-mlops-service:verify"),
            timeout_seconds=state.get("sandbox_timeout_seconds", 60),
            binary_files=state.get("binary_files"),
        )
        logs.append(f"sandbox: [LLMOps] executed={res.executed}, passed={res.passed}")
        hist = list(state.get("debug_history", []))
        if res.executed and res.passed and hist:
            hist[-1] = {**hist[-1], "resolved": True}
        return {
            "sandbox_executed": res.executed,
            "sandbox_passed": res.passed if res.executed else None,
            "sandbox_output": res.output,
            "debug_history": hist,
            "stage_logs": logs,
        }

    def debug_node(state: LLMOpsState) -> dict:
        if llm_client is None:
            raise RuntimeError("LLMClient is required to run debug_node.")
        attempts = state.get("debug_attempts", 0) + 1
        result = debug_project_files(
            failure_output=state.get("sandbox_output") or "",
            files=state["files"],
            llm_client=llm_client,
            ir=state.get("ir"),
            infra_files=state.get("infra_files"),
            required_files=LLMOPS_REQUIRED_PY,
        )
        verdict = judge_generated_llmops_project(state["ir"], result.updated_files)
        entry: dict[str, object] = {
            "attempt": attempts,
            "source": "sandbox",
            "error_type": result.diagnosis.error_type,
            "summary": result.diagnosis.summary,
            "failing_files": result.diagnosis.failing_files,
            "patched_files": result.patched_paths,
            "validation_ok": len(result.validation_errors) == 0,
            "judge_ok": verdict.approved,
            "resolved": False,
        }
        logs = list(state.get("stage_logs", []))
        logs.append(f"debug: [LLMOps] attempt {attempts} patched={len(result.patched_paths)} file(s)")
        return {
            "generated_py": {k: v for k, v in result.updated_files.items() if k.endswith(".py") and k not in state["infra_files"]},
            "files": result.updated_files,
            "validation_errors": result.validation_errors,
            "judge_approved": verdict.approved,
            "judge_score": verdict.score,
            "judge_feedback": verdict.feedback,
            "judge_checks": verdict.checks,
            "debug_attempts": attempts,
            "debug_history": [*list(state.get("debug_history", [])), entry],
            "warnings": list(state.get("warnings", [])) + result.rejected_warnings,
            "stage_logs": logs,
        }

    def package_node(state: LLMOpsState) -> dict:
        errors = state.get("validation_errors", [])
        judge_approved = state.get("judge_approved", False)
        sandbox_exec = state.get("sandbox_executed", False)
        sandbox_ok = (not sandbox_exec) or (state.get("sandbox_passed") is True)
        status = "completed" if (not errors and judge_approved and sandbox_ok) else "completed_with_warnings"
        warnings = list(state.get("warnings", []))
        if not judge_approved:
            warnings.extend(f"Judge concern: {item}" for item in state.get("judge_feedback", []))

        diff_report = DiffReport(
            job_id=state["job_id"],
            pipeline_mode="llmops",
            removed_magics=state["ir"].removed_magics,
            rewritten_paths=state.get("rewritten_paths", {}),
            inferred_dependencies=state.get("inferred_dependencies", []),
            warnings=warnings,
            repair_attempts=state.get("repair_attempts", 0),
            debug_attempts=state.get("debug_attempts", 0),
            debug_history=list(state.get("debug_history", [])),
            validation_passed=len(errors) == 0,
            judge_approved=judge_approved,
            judge_score=state.get("judge_score", 0.0),
            judge_feedback=list(state.get("judge_feedback", [])),
            judge_checks=list(state.get("judge_checks", [])),
            sandbox_executed=sandbox_exec,
            sandbox_passed=state.get("sandbox_passed"),
            sandbox_output=state.get("sandbox_output"),
        )
        logs = list(state.get("stage_logs", []))
        logs.append(f"package: [LLMOps] wrote workspace and zip archive (status={status})")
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

    def route_val(state: LLMOpsState) -> Literal["repair", "judge"]:
        if state.get("validation_errors") and state.get("repair_attempts", 0) < state.get("max_repair_retries", 3):
            return "repair"
        return "judge"

    def route_judge(state: LLMOpsState) -> Literal["repair", "sandbox"]:
        if not state.get("judge_approved", False) and state.get("repair_attempts", 0) < state.get("max_repair_retries", 3):
            return "repair"
        return "sandbox"

    def route_sandbox(state: LLMOpsState) -> Literal["debug", "package"]:
        if (
            state.get("sandbox_executed", False)
            and state.get("sandbox_passed") is False
            and llm_client is not None
            and state.get("debug_attempts", 0) < state.get("max_debug_retries", 2)
        ):
            return "debug"
        return "package"

    builder = StateGraph(LLMOpsState)
    builder.add_node("ingest", ingest_node)
    builder.add_node("refactor", llmops_refactor_node)
    builder.add_node("validate", validate_node)
    builder.add_node("repair", repair_node)
    builder.add_node("judge", llmops_judge_node)
    builder.add_node("sandbox", sandbox_node)
    builder.add_node("debug", debug_node)
    builder.add_node("package", package_node)

    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "refactor")
    builder.add_edge("refactor", "validate")
    builder.add_conditional_edges("validate", route_val, {"repair": "repair", "judge": "judge"})
    builder.add_conditional_edges("judge", route_judge, {"repair": "repair", "sandbox": "sandbox"})
    builder.add_edge("repair", "validate")
    builder.add_conditional_edges("sandbox", route_sandbox, {"debug": "debug", "package": "package"})
    builder.add_edge("debug", "sandbox")
    builder.add_edge("package", END)
    return builder.compile()


def get_llmops_mermaid() -> str:
    return build_llmops_graph(llm_client=None).get_graph().draw_mermaid()
