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
