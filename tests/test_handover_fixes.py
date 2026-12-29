from unittest.mock import MagicMock, patch

from src.agent.llm_client import (
    _parse_duration_seconds,
    _parse_json_object,
    _retry_wait_seconds,
    _strip_code_fences,
)
from src.agent.refactorer import build_repair_prompt
from src.agent.validator import validate_python_file
from src.packaging.git_ops import get_latest_main_deploy_status


def test_strip_code_fences_and_parse_json_object() -> None:
    raw = '{"src/a.py": "```python\\ndef f():\\n    return 1\\n```", "src/b.py": "x = 2\\n"}'
    parsed = _parse_json_object(raw)
    assert parsed["src/a.py"] == "def f():\n    return 1"
    # Clean code without backticks keeps original formatting untouched.
    assert parsed["src/b.py"] == "x = 2\n"
    assert _strip_code_fences("print('ok')\n") == "print('ok')\n"


def test_retry_duration_and_wait_bounds() -> None:
    assert _parse_duration_seconds("25.5s") == 25.5
    assert _parse_duration_seconds("1m2.5s") == 62.5
    assert _parse_duration_seconds("") is None
    assert _retry_wait_seconds({"retry-after": "500"}, 0, 429) == 65.0
    assert _retry_wait_seconds({"retry-after": "0.5"}, 0, 429) == 2.0
    assert _retry_wait_seconds({}, 1, 503) == 20.0


def test_validator_catches_pydantic_v1_patterns() -> None:
    bad = (
        "from pydantic import BaseModel, conlist, validator\n"
        "class Req(BaseModel):\n"
        "    xs: conlist(float, min_items=1)\n"
        "    @validator('xs')\n"
        "    def check(cls, v):\n"
        "        return v\n"
    )
    errs = validate_python_file("src/predict.py", bad)
    assert any("@validator" in e for e in errs)
    assert any("min_items" in e for e in errs)


def test_repair_prompt_requests_full_rewrite_on_syntax_error() -> None:
    prompt = build_repair_prompt(
        ["src/predict.py: SyntaxError at line 16, col 32: invalid syntax"],
        {"src/predict.py": "class predict(cls, Any, request: Req):\n    pass\n"},
    )
    assert "rewrite that entire Python file cleanly from scratch" in prompt


def test_optional_ghcr_failure_is_non_fatal_only_when_deploy_succeeds() -> None:
    def _mock_client(jobs_payload):
        runs_resp = MagicMock(status_code=200)
        runs_resp.raise_for_status.return_value = None
        runs_resp.json.return_value = {
            "workflow_runs": [
                {
                    "id": 100,
                    "event": "push",
                    "status": "completed",
                    "conclusion": "failure",
                    "html_url": "https://github.com/acme/svc/actions/runs/100",
                    "name": "CI/CD",
                }
            ]
        }
        jobs_resp = MagicMock(status_code=200)
        jobs_resp.json.return_value = {"jobs": jobs_payload}
        inst = MagicMock()
        inst.__enter__.return_value = inst
        inst.get.side_effect = [runs_resp, jobs_resp]
        return inst

    # Optional publish-ghcr failed, but Azure deploy succeeded -> passed
    with patch("src.packaging.git_ops.httpx.Client", return_value=_mock_client([
        {"name": "test", "status": "completed", "conclusion": "success"},
        {"name": "publish-ghcr", "status": "completed", "conclusion": "failure"},
        {"name": "deploy", "status": "completed", "conclusion": "success"},
    ])):
        res = get_latest_main_deploy_status("ghp_tok", "acme/svc", base_branch="main")
        assert res.ci_status == "passed"

    # Real build-and-push failure -> still failed!
    with patch("src.packaging.git_ops.httpx.Client", return_value=_mock_client([
        {"name": "test", "status": "completed", "conclusion": "success"},
        {"name": "build-and-push", "status": "completed", "conclusion": "failure"},
        {"name": "deploy", "status": "completed", "conclusion": "skipped"},
    ])):
        res2 = get_latest_main_deploy_status("ghp_tok", "acme/svc", base_branch="main")
        assert res2.ci_status == "failed"


def test_joblib_pkl_safe_inspection_and_malicious_block(tmp_path) -> None:
    import joblib
    import pickle
    import pytest
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    from src.ingestion.parser import NotebookIngestionError
    from src.ingestion.pickle_inspector import parse_pickle_bytes

    X, y = load_iris(return_X_y=True)
    clf = LogisticRegression(max_iter=200).fit(X, y)
    jb_path = tmp_path / "iris_joblib.pkl"
    joblib.dump(clf, jb_path)
    ir = parse_pickle_bytes(jb_path.read_bytes(), filename="iris_joblib.pkl")
    assert "scikit-learn" in ir.detected_frameworks

    # Malicious pickle payload must STILL be rejected!
    class _Evil:
        def __reduce__(self):
            import os
            return (os.system, ("echo blocked",))

    with pytest.raises(NotebookIngestionError, match="forbidden executable global"):
        parse_pickle_bytes(pickle.dumps(_Evil()), filename="evil.pkl")


def test_learnings_rules_loaded_and_ollama_fallback() -> None:
    from src.agent.learnings import load_learnings_rules
    from src.agent.llm_client import OpenAICompatibleLLMClient

    rules = load_learnings_rules()
    assert "[L001]" in rules and "[L016]" in rules

    # When cloud API key is missing and Ollama is reachable, routes to local Ollama cleanly.
    client = OpenAICompatibleLLMClient(
        api_key=None,
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1",
        ollama_fallback_enabled=True,
    )
    assert client.is_configured is True
    with (
        patch.object(client, "_ollama_reachable", return_value=True),
        patch.object(client, "_call_chat_completions", return_value={"src/a.py": "x = 1\n"}) as mock_call,
    ):
        out = client.generate_json("sys", "usr")
        assert out == {"src/a.py": "x = 1\n"}
        assert "11434" in mock_call.call_args.kwargs["base_url"]


def test_llmops_graph_accepts_pkl_without_unpack_crash() -> None:
    from unittest.mock import MagicMock
    from src.agent.llmops_graph import build_llmops_graph
    import joblib
    import io
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    buf = io.BytesIO()
    joblib.dump(LogisticRegression(max_iter=200).fit(X, y), buf)
    fake_llm = MagicMock()
    fake_llm.generate_json.return_value = {
        "src/llm_app.py": "import yaml\nfrom pathlib import Path\nfrom src.guardrails import validate_input, validate_output\nfrom src.llm_observability import telemetry\ndef ask(q: str) -> str:\n    cfg = yaml.safe_load(Path('prompts/registry.yaml').read_text())\n    validate_input(q)\n    telemetry.record('m', 1, 1, 1.0, True)\n    return validate_output(q)\n",
        "app/main.py": "from contextlib import asynccontextmanager\nfrom fastapi import FastAPI\nfrom fastapi.responses import PlainTextResponse\nfrom pydantic import BaseModel\nfrom src.llm_observability import telemetry\n@asynccontextmanager\nasync def lifespan(app: FastAPI):\n    yield\napp = FastAPI(lifespan=lifespan)\nclass ChatReq(BaseModel):\n    prompt: str\n@app.get('/health')\ndef h():\n    return {'status': 'ok'}\n@app.get('/metrics')\ndef m():\n    return PlainTextResponse(telemetry.render_prometheus())\n@app.get('/monitor')\ndef mon():\n    return telemetry.summary()\n@app.post('/chat')\ndef c(req: ChatReq):\n    return {'reply': req.prompt}\n",
        "tests/test_smoke.py": "def test_ok():\n    assert True\n",
    }
    graph = build_llmops_graph(llm_client=fake_llm)
    # Run just ingest through package using a temp workspace
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as tmp:
        res = graph.invoke({
            "job_id": "pkl01",
            "notebook_name": "model.pkl",
            "raw_bytes": buf.getvalue(),
            "app_name": "llm-pkl",
            "deploy_targets": ["azure"],
            "max_repair_retries": 0,
            "max_debug_retries": 0,
            "workspaces_dir": tmp,
            "enable_sandbox_verify": False,
        })
        assert (Path(tmp) / "pkl01" / "repo" / "models" / "model.pkl").exists()
        assert res["status"] in {"completed", "completed_with_warnings"}


def test_llm_client_retries_bounded_and_emits_status_callback() -> None:
    import httpx
    from unittest.mock import MagicMock
    from src.agent.llm_client import OpenAICompatibleLLMClient

    messages: list[str] = []
    client = OpenAICompatibleLLMClient(
        api_key="test-key",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        ollama_fallback_enabled=False,
    ).with_status_callback(messages.append)

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429 = httpx.Response(429, headers={"retry-after": "2"}, request=req)
    resp_ok = httpx.Response(
        200,
        json={"choices": [{"message": {"content": '{"src/a.py": "x = 1\\n"}'}}]},
        request=req,
    )
    mock_http = MagicMock()
    mock_http.__enter__.return_value = mock_http
    mock_http.post.side_effect = [resp_429, resp_ok]

    with (
        patch("src.agent.llm_client.httpx.Client", return_value=mock_http),
        patch("src.agent.llm_client.time.sleep") as mock_sleep,
    ):
        out = client.generate_json("sys", "usr")

    assert out == {"src/a.py": "x = 1\n"}
    mock_sleep.assert_called_once_with(3.0)
    assert any("HTTP 429" in m and "attempt 2/4" in m for m in messages)


def test_run_pipeline_job_advances_stage_before_llm_completes(tmp_path) -> None:
    import json
    from app.main import _run_pipeline_job
    from src.agent.llm_client import OpenAICompatibleLLMClient
    from src.config import Settings
    from src.packaging.job_store import JobStore

    nb_bytes = json.dumps({
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {"id": "cell-1", "cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import numpy as np\nx = np.array([1, 2])\n"]}
        ],
    }).encode("utf-8")

    settings = Settings(
        workspaces_dir=tmp_path / "ws",
        jobs_db_path=tmp_path / "jobs.db",
        llm_api_key="test-key",
        ollama_fallback_enabled=False,
        max_repair_retries=0,
        max_debug_retries=0,
    )
    store = JobStore(settings.jobs_db_path)
    store.create_job("abc123def456", "sample.ipynb", owner_id="u1", pipeline_mode="mlops")

    seen_stage_during_llm: list[str] = []

    def fake_call_chat_completions(self, **kwargs):
        rec = store.get_job("abc123def456")
        assert rec is not None
        seen_stage_during_llm.append(rec["current_stage"])
        self._emit_status("llm: test retry status")
        return {
            "src/data.py": "def load_data():\n    return [1, 2]\n",
            "src/train.py": "from src.mlflow_utils import start_mlflow_run, log_training_summary\ndef train():\n    with start_mlflow_run(experiment_name='e'):\n        log_training_summary(params={}, metrics={})\n",
            "src/predict.py": "from pydantic import BaseModel\nclass Req(BaseModel):\n    x: float\n",
            "app/main.py": "from contextlib import asynccontextmanager\nfrom fastapi import FastAPI\n@asynccontextmanager\nasync def lifespan(app: FastAPI):\n    yield\napp = FastAPI(lifespan=lifespan)\n@app.get('/health')\ndef health():\n    return {'status': 'ok'}\n",
            "tests/test_smoke.py": "def test_ok():\n    assert True\n",
        }

    client = OpenAICompatibleLLMClient(
        api_key="test-key",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        ollama_fallback_enabled=False,
    )
    with patch.object(OpenAICompatibleLLMClient, "_call_chat_completions", fake_call_chat_completions):
        _run_pipeline_job(
            job_id="abc123def456",
            notebook_name="sample.ipynb",
            raw_bytes=nb_bytes,
            app_name="svc",
            deploy_targets=["azure"],
            enable_sandbox=False,
            settings=settings,
            llm_client=client,
            store=store,
            pipeline_mode="mlops",
        )

    assert seen_stage_during_llm == ["refactor"]
    final_rec = store.get_job("abc123def456")
    assert final_rec is not None
    assert any("llm: test retry status" in line for line in final_rec["stage_logs"])


def test_llm_client_fails_fast_on_terminal_429_and_reports_reason() -> None:
    import httpx
    import pytest
    from unittest.mock import MagicMock
    from src.agent.llm_client import OpenAICompatibleLLMClient

    client = OpenAICompatibleLLMClient(
        api_key="gsk_test",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        ollama_fallback_enabled=False,
    )
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_tpd = httpx.Response(
        429,
        headers={"retry-after": "900"},
        json={
            "error": {
                "message": "Rate limit reached for model openai/gpt-oss-120b on tokens per minute (TPM): Limit 8000, Requested 11240."
            }
        },
        request=req,
    )
    mock_http = MagicMock()
    mock_http.__enter__.return_value = mock_http
    mock_http.post.return_value = resp_tpd

    with (
        patch("src.agent.llm_client.httpx.Client", return_value=mock_http),
        patch("src.agent.llm_client.time.sleep") as mock_sleep,
    ):
        with pytest.raises(RuntimeError, match="Limit 8000, Requested 11240"):
            client.generate_json("sys", "usr")

    mock_sleep.assert_not_called()
    assert mock_http.post.call_count == 1


def test_llm_client_cancels_retry_when_job_deleted() -> None:
    import httpx
    import pytest
    from unittest.mock import MagicMock
    from src.agent.llm_client import OpenAICompatibleLLMClient

    cancelled = {"flag": False}

    def cancel_fn() -> bool:
        return cancelled["flag"]

    client = OpenAICompatibleLLMClient(
        api_key="gsk_test",
        model="openai/gpt-oss-120b",
        base_url="https://api.groq.com/openai/v1",
        ollama_fallback_enabled=False,
    ).with_status_callback(lambda _m: None, cancel_check=cancel_fn)

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429 = httpx.Response(429, headers={"retry-after": "60"}, request=req)
    mock_http = MagicMock()
    mock_http.__enter__.return_value = mock_http
    mock_http.post.return_value = resp_429

    def flip_cancel(_secs: float) -> None:
        cancelled["flag"] = True

    with (
        patch("src.agent.llm_client.httpx.Client", return_value=mock_http),
        patch("src.agent.llm_client.time.sleep", side_effect=flip_cancel),
    ):
        with pytest.raises(RuntimeError, match="cancelled or deleted"):
            client.generate_json("sys", "usr")

    assert mock_http.post.call_count == 1


