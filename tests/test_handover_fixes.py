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
