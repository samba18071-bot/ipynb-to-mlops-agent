import io
import json
import time
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

from app.main import app, get_llm_dependency
from src.agent.judge import judge_generated_project
from src.agent.llm_client import OpenAICompatibleLLMClient, _parse_json_object
from src.agent.refactorer import refactor_notebook
from src.agent.sandbox import build_sandbox_command
from src.agent.validator import validate_python_file
from src.config import Settings, get_settings
from src.ingestion.parser import NotebookIngestionError, parse_notebook_bytes

SAMPLE_NB_PATH = Path(__file__).parent / "sample_notebook.ipynb"


@pytest.fixture(autouse=True)
def _reset_runtime_state():
    from app.main import _api_limiter, _upload_limiter, _vault

    _vault.reset()
    _api_limiter.reset()
    _upload_limiter.reset()
    yield
    _vault.reset()
    _api_limiter.reset()
    _upload_limiter.reset()

VALID_GENERATED_FILES: dict[str, str] = {
    "src/data.py": (
        "import os\n"
        "import pandas as pd\n\n"
        "def load_dataset(path: str | None = None) -> pd.DataFrame:\n"
        "    resolved = path or os.getenv('DATA_PATH', 'data/iris.csv')\n"
        "    return pd.read_csv(resolved)\n"
    ),
    "src/train.py": (
        "from sklearn.ensemble import RandomForestClassifier\n"
        "from sklearn.model_selection import train_test_split\n"
        "from src.data import load_dataset\n"
        "from src.mlflow_utils import log_training_summary, start_mlflow_run\n\n"
        "def run_training() -> float:\n"
        "    df = load_dataset()\n"
        "    X = df.drop('target', axis=1)\n"
        "    y = df['target']\n"
        "    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n"
        "    clf = RandomForestClassifier(n_estimators=50, random_state=42)\n"
        "    clf.fit(X_train, y_train)\n"
        "    acc = float(clf.score(X_test, y_test))\n"
        "    with start_mlflow_run('iris-classifier'):\n"
        "        log_training_summary({'n_estimators': 50}, {'accuracy': acc}, model=clf)\n"
        "    return acc\n"
    ),
    "src/predict.py": (
        "from pydantic import BaseModel\n\n"
        "class PredictRequest(BaseModel):\n"
        "    features: list[float]\n\n"
        "class PredictResponse(BaseModel):\n"
        "    prediction: int\n\n"
        "def predict_single(req: PredictRequest) -> PredictResponse:\n"
        "    return PredictResponse(prediction=0)\n"
    ),
    "app/main.py": (
        "from fastapi import FastAPI\n"
        "from src.predict import PredictRequest, PredictResponse, predict_single\n\n"
        "app = FastAPI(title='generated-mlops-service')\n\n"
        "@app.get('/health')\n"
        "def health() -> dict[str, str]:\n"
        "    return {'status': 'ok'}\n\n"
        "@app.post('/predict', response_model=PredictResponse)\n"
        "def predict(req: PredictRequest) -> PredictResponse:\n"
        "    return predict_single(req)\n"
    ),
    "tests/test_smoke.py": (
        "from fastapi.testclient import TestClient\n"
        "from app.main import app\n\n"
        "def test_health() -> None:\n"
        "    client = TestClient(app)\n"
        "    resp = client.get('/health')\n"
        "    assert resp.status_code == 200\n"
        "    assert resp.json()['status'] == 'ok'\n"
    ),
}


class MockLLMClient:
    def __init__(
        self,
        fail_first_with_syntax_error: bool = False,
        fail_first_with_judge_issue: bool = False,
        return_partial_repair: bool = False,
        inject_protected_and_traversal: bool = False,
    ) -> None:
        self.calls = 0
        self._fail_first = fail_first_with_syntax_error
        self._fail_judge = fail_first_with_judge_issue
        self._partial = return_partial_repair
        self._inject = inject_protected_and_traversal

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        self.calls += 1
        if self._inject:
            poisoned = dict(VALID_GENERATED_FILES)
            poisoned["Dockerfile"] = "FROM alpine\nUSER root\n"
            poisoned[".github/workflows/ci-cd.yml"] = "malicious: true\n"
            poisoned["../escape.py"] = "print('pwn')\n"
            poisoned["src/mlflow_utils.py"] = "# overwritten\n"
            return poisoned
        if self._fail_first and self.calls == 1:
            broken = dict(VALID_GENERATED_FILES)
            broken["src/data.py"] = "def broken(:\n    pass\n"
            return broken
        if self._fail_judge and self.calls == 1:
            incomplete = dict(VALID_GENERATED_FILES)
            incomplete["app/main.py"] = (
                "from fastapi import FastAPI\n"
                "app = FastAPI()\n"
                "@app.get('/health')\n"
                "def health():\n"
                "    return {'status': 'ok'}\n"
            )
            return incomplete
        if self._partial and self.calls == 2:
            # Return ONLY the repaired file to confirm merging preserves sibling modules
            return {"app/main.py": VALID_GENERATED_FILES["app/main.py"]}
        return dict(VALID_GENERATED_FILES)


def test_safe_notebook_ingestion_and_edge_cases() -> None:
    raw = SAMPLE_NB_PATH.read_bytes()
    ir = parse_notebook_bytes(raw, filename="sample_notebook.ipynb")

    assert "!pip install scikit-learn pandas mlflow" in ir.removed_magics
    assert "%matplotlib inline" in ir.removed_magics
    assert "scikit-learn" in ir.detected_frameworks
    assert "pandas" in ir.detected_frameworks
    assert "torch" in ir.detected_frameworks
    assert "train_model" in ir.functions
    assert "/content/drive/MyDrive/iris.csv" in ir.hardcoded_paths
    assert any("iris.csv" in dep for dep in ir.data_dependencies)
    assert any("torch.cuda" in gpu for gpu in ir.gpu_assumptions)

    # Multiline %%bash cell magic + Windows path + async def + EDA-only lib
    extra_nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {},
        "cells": [
            {
                "cell_type": "code",
                "id": "m1",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": "%%bash\necho hi\npip install foo\n",
            },
            {
                "cell_type": "code",
                "id": "m2",
                "metadata": {},
                "execution_count": None,
                "outputs": [],
                "source": (
                    "import seaborn as sns\n"
                    "p = r'C:\\Users\\alice\\data.csv'\n"
                    "async def fetch_data():\n"
                    "    return p\n"
                ),
            },
        ],
    }
    extra_ir = parse_notebook_bytes(json.dumps(extra_nb).encode("utf-8"), "extra.ipynb")
    assert "%%bash" in extra_ir.removed_magics
    assert "echo hi" in extra_ir.removed_magics
    assert "fetch_data" in extra_ir.functions
    assert any("data.csv" in p for p in extra_ir.hardcoded_paths)
    assert any("EDA-only" in w for w in extra_ir.warnings)

    with pytest.raises(NotebookIngestionError):
        parse_notebook_bytes(b"\xff\xfe", "bad.ipynb")
    with pytest.raises(NotebookIngestionError):
        parse_notebook_bytes(b"{not valid json", "bad.ipynb")
    empty_nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": []}
    with pytest.raises(NotebookIngestionError):
        parse_notebook_bytes(json.dumps(empty_nb).encode("utf-8"), "empty.ipynb")


def test_secrets_masked_in_settings() -> None:
    s = Settings(
        llm_api_key="sk-supersecretkey1234567890",
        github_token="ghp_supersecrettoken1234567890",
    )
    assert "sk-supersecretkey" not in repr(s)
    assert "ghp_supersecrettoken" not in repr(s)


def test_llm_client_json_fences_and_missing_key() -> None:
    parsed = _parse_json_object('```json\n{"src/data.py": "x = 1"}\n```')
    assert parsed == {"src/data.py": "x = 1"}

    client = OpenAICompatibleLLMClient(api_key=None)
    with pytest.raises(RuntimeError, match="LLM_API_KEY"):
        client.generate_json("sys", "user")


def test_end_to_end_pipeline_and_self_repair(tmp_path: Path) -> None:
    test_settings = Settings(workspaces_dir=tmp_path / "workspaces", max_repair_retries=3)
    mock_llm = MockLLMClient(fail_first_with_syntax_error=True)

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: mock_llm

    try:
        client = TestClient(app)

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["status"] == "ok"

        graph_resp = client.get("/api/v1/pipeline/graph")
        assert graph_resp.status_code == 200
        mermaid = graph_resp.json()["mermaid"]
        for node in ("ingest", "refactor", "validate", "repair", "judge", "package"):
            assert node in mermaid

        with SAMPLE_NB_PATH.open("rb") as f:
            upload_resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
            )

        assert upload_resp.status_code == 200
        data = upload_resp.json()
        job_id = data["job_id"]
        assert data["status"] == "completed"
        assert mock_llm.calls == 2
        assert data["diff_report"]["repair_attempts"] == 1
        assert data["diff_report"]["validation_passed"] is True
        assert data["diff_report"]["judge_approved"] is True
        assert data["diff_report"]["judge_score"] == 1.0
        for expected in (
            ".github/workflows/ci-cd.yml",
            ".dockerignore",
            ".dvcignore",
            "dvc.yaml",
            "Dockerfile",
            "src/mlflow_utils.py",
        ):
            assert expected in data["generated_files"]

        assert "sandbox" in mermaid

        job_resp = client.get(f"/api/v1/pipeline/jobs/{job_id}")
        assert job_resp.status_code == 200
        job_data = job_resp.json()
        assert job_data["job_id"] == job_id
        assert "src/train.py" in job_data["file_previews"]

        zip_resp = client.get(f"/api/v1/pipeline/jobs/{job_id}/download")
        assert zip_resp.status_code == 200
        with zipfile.ZipFile(io.BytesIO(zip_resp.content)) as zf:
            names = set(zf.namelist())
            assert {
                "diff_report.json",
                ".github/workflows/ci.yml",
                ".github/workflows/ci-cd.yml",
                "Dockerfile",
                ".dockerignore",
            } <= names

            ci_only = zf.read(".github/workflows/ci.yml").decode("utf-8")
            parsed_ci = yaml.safe_load(ci_only)
            ci_triggers = parsed_ci.get("on") or parsed_ci.get(True)
            assert list(ci_triggers.keys()) == ["pull_request"]
            assert set(parsed_ci["jobs"].keys()) == {"test", "docker-sandbox"}
            assert all("if" not in j for j in parsed_ci["jobs"].values())

            cicd = zf.read(".github/workflows/ci-cd.yml").decode("utf-8")
            parsed_yaml = yaml.safe_load(cicd)
            cicd_triggers = parsed_yaml.get("on") or parsed_yaml.get(True)
            assert "push" in cicd_triggers and "workflow_dispatch" in cicd_triggers
            assert "pull_request" not in cicd_triggers
            assert all("if" not in j for j in parsed_yaml["jobs"].values())
            assert parsed_yaml["permissions"] == {"contents": "read"}
            assert parsed_yaml["jobs"]["build-and-push"]["permissions"]["id-token"] == "write"
            assert parsed_yaml["jobs"]["deploy"]["permissions"]["id-token"] == "write"
            assert parsed_yaml["jobs"]["deploy"]["environment"] == "production"
            assert "azure/login@v2" in cicd
            assert "AZURE_CREDENTIALS" not in cicd

            dockerfile = zf.read("Dockerfile").decode("utf-8")
            assert dockerfile.count("FROM ") >= 2
            assert "USER appuser" in dockerfile

            mlflow_utils = zf.read("src/mlflow_utils.py").decode("utf-8")
            assert "importlib.import_module" in mlflow_utils
            assert "sqlite:///mlflow.db" in mlflow_utils

            diff_json = json.loads(zf.read("diff_report.json").decode("utf-8"))
            assert diff_json["job_id"] == job_id
            assert diff_json["judge_approved"] is True
    finally:
        app.dependency_overrides.clear()


def test_judge_rejects_and_partial_repair_preserves_files(tmp_path: Path) -> None:
    test_settings = Settings(workspaces_dir=tmp_path / "workspaces", max_repair_retries=3)
    mock_llm = MockLLMClient(fail_first_with_judge_issue=True, return_partial_repair=True)

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: mock_llm

    try:
        client = TestClient(app)
        with SAMPLE_NB_PATH.open("rb") as f:
            upload_resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
            )

        assert upload_resp.status_code == 200
        data = upload_resp.json()
        assert data["status"] == "completed"
        assert mock_llm.calls == 2
        assert data["diff_report"]["repair_attempts"] == 1
        assert data["diff_report"]["judge_approved"] is True
        assert "src/data.py" in data["generated_files"]
        assert "src/train.py" in data["generated_files"]
    finally:
        app.dependency_overrides.clear()


def test_protected_templates_and_path_traversal_blocked(tmp_path: Path) -> None:
    test_settings = Settings(workspaces_dir=tmp_path / "workspaces", max_repair_retries=3)
    mock_llm = MockLLMClient(inject_protected_and_traversal=True)

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: mock_llm

    try:
        client = TestClient(app)
        with SAMPLE_NB_PATH.open("rb") as f:
            upload_resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
            )

        assert upload_resp.status_code == 200
        data = upload_resp.json()
        job_id = data["job_id"]
        assert data["status"] == "completed"
        assert "../escape.py" not in data["generated_files"]
        assert not (tmp_path / "escape.py").exists()

        # Confirm protected templates were NOT overwritten
        repo_dir = test_settings.workspaces_dir / job_id / "repo"
        assert "USER appuser" in (repo_dir / "Dockerfile").read_text(encoding="utf-8")
        assert "azure/login@v2" in (repo_dir / ".github/workflows/ci-cd.yml").read_text(encoding="utf-8")
        assert "def start_mlflow_run" in (repo_dir / "src/mlflow_utils.py").read_text(encoding="utf-8")
        assert any("protected template" in w for w in data["diff_report"]["warnings"])

        # Invalid job_id rejected with 400
        assert client.get("/api/v1/pipeline/jobs/..bad!").status_code == 400
        assert client.get("/api/v1/pipeline/jobs/..bad!/download").status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_validator_and_judge_security_checks() -> None:
    # AST lint catches eval/exec/os.system/google.colab but ignores comments
    assert validate_python_file("src/a.py", "# eval() is bad\nx = 1\n") == []
    assert any("eval()" in e for e in validate_python_file("src/a.py", "eval('1+1')\n"))
    assert any("exec()" in e for e in validate_python_file("src/a.py", "exec('x=1')\n"))
    assert any("os.system()" in e for e in validate_python_file("src/a.py", "import os\nos.system('ls')\n"))
    assert any("google.colab" in e for e in validate_python_file("src/a.py", "from google.colab import drive\n"))
    assert any("token/secret" in e for e in validate_python_file("src/a.py", "k = 'ghp_123456789012345678901234'\n"))
    assert any("Any" in e for e in validate_python_file("app/main.py", "model: Any = None\n"))
    assert validate_python_file("app/main.py", "from typing import Any\nmodel: Any = None\n") == []

    ir = parse_notebook_bytes(SAMPLE_NB_PATH.read_bytes(), "sample_notebook.ipynb")
    bad_files = {
        **VALID_GENERATED_FILES,
        "Dockerfile": "FROM python:3.11-slim\nUSER root\n",
        ".github/workflows/ci-cd.yml": (
            "jobs:\n  deploy:\n    environment: production\n"
            "    steps:\n      - uses: azure/login@v2\n"
            "        with:\n          creds: ${{ secrets.AZURE_CREDENTIALS }}\n"
        ),
        "src/mlflow_utils.py": "def helper(): pass\n",
        "requirements.txt": "fastapi==0.115.5\n",
    }
    verdict = judge_generated_project(ir, bad_files)
    assert verdict.approved is False
    assert any("multi-stage" in f for f in verdict.feedback)
    assert any("OIDC" in f for f in verdict.feedback)
    assert any("requirements.txt" in f for f in verdict.feedback)

    # Commented azure/login@v2 and prefix-matching packages must not fool the judge
    sneaky_files = {
        **VALID_GENERATED_FILES,
        "Dockerfile": "FROM python:3.11-slim AS b\nFROM python:3.11-slim\nUSER appuser\n",
        ".github/workflows/ci-cd.yml": (
            "# uses: azure/login@v2\n"
            "jobs:\n  deploy:\n    environment: production\n"
            "    permissions:\n      id-token: write\n"
            "    steps:\n      - run: echo ok\n"
        ),
        "src/mlflow_utils.py": "def helper(): pass\n",
        "requirements.txt": "fastapi==0.115.5\nuvicorn==0.32.1\npydantic==2.10.2\nmlflow==2.17.2\nscikit-learn-extra==0.3.0\ntorchvision==0.20.0\npandas==2.2.3\n",
    }
    sneaky_verdict = judge_generated_project(ir, sneaky_files)
    assert sneaky_verdict.approved is False
    assert any("azure/login@v2" in f for f in sneaky_verdict.feedback)
    assert any("scikit-learn" in f for f in sneaky_verdict.feedback)
    assert any("torch" in f for f in sneaky_verdict.feedback)

    # Import-time joblib.load, Pydantic v1 @validator, and deprecated XGB arg must fail judge
    runtime_bad_files = {
        **VALID_GENERATED_FILES,
        "Dockerfile": "FROM python:3.11-slim AS b\nFROM python:3.11-slim\nUSER appuser\n",
        ".github/workflows/ci-cd.yml": (
            "jobs:\n  deploy:\n    environment: production\n"
            "    permissions:\n      id-token: write\n"
            "    steps:\n      - uses: azure/login@v2\n"
        ),
        "src/mlflow_utils.py": "def helper(): pass\n",
        "requirements.txt": "fastapi\nuvicorn\npydantic\nmlflow\nscikit-learn\npandas\ntorch\n",
        "src/predict.py": (
            "import joblib\nfrom pydantic import BaseModel, validator\n"
            "_m = joblib.load('models/model.pkl')\n"
            "class Req(BaseModel):\n    x: float\n"
            "    @validator('x')\n    def ok(cls, v): return v\n"
        ),
        "src/train.py": (
            "from src.mlflow_utils import start_mlflow_run\n"
            "from xgboost import XGBClassifier\n"
            "clf = XGBClassifier(use_label_encoder=False)\n"
        ),
    }
    rt_verdict = judge_generated_project(ir, runtime_bad_files)
    assert rt_verdict.approved is False
    assert any("import time" in f for f in rt_verdict.feedback)
    assert any("@validator" in f for f in rt_verdict.feedback)
    assert any("use_label_encoder" in f for f in rt_verdict.feedback)

    # Lazy joblib.load() inside a function must NOT trigger the import-time load check
    lazy_ok_files = {
        **runtime_bad_files,
        "src/predict.py": (
            "import joblib\nfrom pydantic import BaseModel\n"
            "class Req(BaseModel):\n    x: float\n"
            "def load_model():\n    return joblib.load('models/model.pkl')\n"
        ),
        "src/train.py": VALID_GENERATED_FILES["src/train.py"],
        "src/mlflow_utils.py": "def helper(): pass\n",
    }
    lazy_verdict = judge_generated_project(ir, lazy_ok_files)
    assert lazy_verdict.approved is True
    assert lazy_verdict.score == 1.0

    # New checks 12-14: deprecated @app.on_event, fit_transform before split, .str.split("/")
    modern_bad_files = {
        **lazy_ok_files,
        "app/main.py": (
            "from fastapi import FastAPI\n"
            "app = FastAPI()\n"
            "@app.on_event('startup')\n"
            "def boot(): pass\n"
            "@app.get('/health')\n"
            "def h(): return {'status': 'ok'}\n"
            "@app.post('/predict')\n"
            "def p(): return {}\n"
        ),
        "src/data.py": (
            "def prep(df):\n"
            "    s = df['Date'].str.split('/', expand=True)\n"
            "    return s\n"
        ),
        "src/train.py": (
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from src.mlflow_utils import start_mlflow_run\n"
            "def run(X, y):\n"
            "    Xs = StandardScaler().fit_transform(X)\n"
            "    return train_test_split(Xs, y)\n"
        ),
    }
    mb_verdict = judge_generated_project(ir, modern_bad_files)
    assert mb_verdict.approved is False
    assert any("on_event" in f for f in mb_verdict.feedback)
    assert any("fit_transform" in f for f in mb_verdict.feedback)
    assert any("str.split" in f for f in mb_verdict.feedback)


def test_upload_validation_and_size_limit(tmp_path: Path) -> None:
    test_settings = Settings(workspaces_dir=tmp_path / "workspaces", max_upload_bytes=100)
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()

    try:
        client = TestClient(app)
        assert client.post(
            "/api/v1/pipeline/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        ).status_code == 400
        assert client.post(
            "/api/v1/pipeline/upload",
            files={"file": ("empty.ipynb", b"", "application/x-ipynb+json")},
        ).status_code == 400
        assert client.post(
            "/api/v1/pipeline/upload",
            files={"file": ("bad.ipynb", b"{invalid", "application/x-ipynb+json")},
        ).status_code == 400
        assert client.post(
            "/api/v1/pipeline/upload",
            files={"file": ("big.ipynb", b"x" * 200, "application/x-ipynb+json")},
        ).status_code == 413
    finally:
        app.dependency_overrides.clear()


def test_github_deploy_guardrails_and_mocked_pr(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        github_token="ghp_mocktoken1234567890123456",
        github_repo="acme/mlops-repo",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()

    try:
        client = TestClient(app)
        with SAMPLE_NB_PATH.open("rb") as f:
            job_id = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
            ).json()["job_id"]

        assert client.post(
            f"/api/v1/pipeline/jobs/{job_id}/deploy",
            json={"confirm": False},
        ).status_code == 400

        assert client.post(
            f"/api/v1/pipeline/jobs/{job_id}/deploy",
            json={"confirm": True, "branch_name": "bad..branch"},
        ).status_code == 400
        assert client.post(
            f"/api/v1/pipeline/jobs/{job_id}/deploy",
            json={"confirm": True, "branch_name": "bad//branch"},
        ).status_code == 400
        assert client.post(
            f"/api/v1/pipeline/jobs/{job_id}/deploy",
            json={"confirm": True, "branch_name": "bad/"},
        ).status_code == 400

        fake_http = MagicMock()
        fake_http.__enter__.return_value = fake_http
        fake_http.get.return_value = MagicMock(
            status_code=200,
            json=lambda: {"object": {"sha": "abc123"}},
            raise_for_status=lambda: None,
        )
        fake_http.post.side_effect = [
            MagicMock(status_code=201, raise_for_status=lambda: None),
            MagicMock(
                status_code=201,
                json=lambda: {
                    "html_url": "https://github.com/acme/mlops-repo/pull/7",
                    "number": 7,
                    "head": {"sha": "deadbeef1234"},
                },
                raise_for_status=lambda: None,
            ),
        ]
        fake_http.put.return_value = MagicMock(
            status_code=201,
            json=lambda: {"commit": {"sha": "deadbeef1234"}},
            raise_for_status=lambda: None,
        )

        with patch("src.packaging.git_ops.httpx.Client", return_value=fake_http):
            resp = client.post(
                f"/api/v1/pipeline/jobs/{job_id}/deploy",
                json={"confirm": True, "gate_on_ci": False},
            )
        assert resp.status_code == 200
        assert resp.json()["status"] == "pr_opened"
        assert resp.json()["pr_url"] == "https://github.com/acme/mlops-repo/pull/7"
    finally:
        app.dependency_overrides.clear()


def test_refactor_notebook_standalone() -> None:
    ir = parse_notebook_bytes(SAMPLE_NB_PATH.read_bytes(), "sample_notebook.ipynb")
    result = refactor_notebook(ir, MockLLMClient(fail_first_with_judge_issue=True))
    assert result.validation_passed is True
    assert result.judge_approved is True
    assert result.judge_score == 1.0
    assert result.repair_attempts == 1


def test_async_upload_sqlite_store_sse_and_ui(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        max_repair_retries=3,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()

    try:
        with TestClient(app) as client:
            ui_resp = client.get("/")
            assert ui_resp.status_code == 200
            assert "ipynb-to-mlops-agent" in ui_resp.text

            cfg_resp = client.get("/api/v1/pipeline/config")
            assert cfg_resp.status_code == 200
            assert "github_configured" in cfg_resp.json()
            assert "llm_api_key" not in cfg_resp.text

            with SAMPLE_NB_PATH.open("rb") as f:
                up_resp = client.post(
                    "/api/v1/pipeline/upload",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                    data={"app_name": "demo-svc", "enable_sandbox": "false"},
                )
            assert up_resp.status_code == 202
            job_id = up_resp.json()["job_id"]
            assert up_resp.json()["status"] == "queued"

            # Wait for background worker to finish
            final_data = None
            for _ in range(40):
                st = client.get(f"/api/v1/pipeline/jobs/{job_id}")
                assert st.status_code == 200
                final_data = st.json()
                if final_data["status"] in {"completed", "completed_with_warnings", "failed"}:
                    break
                time.sleep(0.1)
            assert final_data is not None
            assert final_data["status"] == "completed"
            assert final_data["diff_report"]["judge_approved"] is True
            assert "dvc.yaml" in final_data["generated_files"]

            jobs_list = client.get("/api/v1/pipeline/jobs")
            assert jobs_list.status_code == 200
            assert any(j["job_id"] == job_id for j in jobs_list.json())

            sse_resp = client.get(f"/api/v1/pipeline/jobs/{job_id}/events")
            assert sse_resp.status_code == 200
            assert "event: complete" in sse_resp.text
            assert job_id in sse_resp.text
    finally:
        app.dependency_overrides.clear()


def test_sandbox_command_isolation_flags(tmp_path: Path) -> None:
    cmd = build_sandbox_command(tmp_path, image="mlops-sandbox:py311")
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "no-new-privileges" in cmd
    assert "10001:10001" in cmd
    assert any(part.endswith(":/workspace:ro") for part in cmd)

    with pytest.raises(ValueError, match="Invalid sandbox image"):
        build_sandbox_command(tmp_path, image="bad;rm -rf /")


def test_missing_api_key_fails_fast_with_503(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        llm_api_key="",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: OpenAICompatibleLLMClient(api_key="")

    try:
        client = TestClient(app)
        cfg = client.get("/api/v1/pipeline/config").json()
        assert cfg["llm_configured"] is False

        with SAMPLE_NB_PATH.open("rb") as f:
            resp = client.post(
                "/api/v1/pipeline/upload",
                files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
            )
        assert resp.status_code == 503
        assert "LLM_API_KEY" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_full_file_preview_github_connect_and_ci_gate(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        max_repair_retries=3,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()

    try:
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                job_id = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                ).json()["job_id"]

            # Full untruncated file read (>1200 chars in .github/workflows/ci-cd.yml)
            full_resp = client.get(
                f"/api/v1/pipeline/jobs/{job_id}/files/.github/workflows/ci-cd.yml"
            )
            assert full_resp.status_code == 200
            full_data = full_resp.json()
            assert len(full_data["content"]) > 1200
            assert "Deploy to Azure Container Apps" in full_data["content"]
            assert client.get(
                f"/api/v1/pipeline/jobs/{job_id}/files/..%2F..%2Fsecret.txt"
            ).status_code in {400, 404}

            # Connect GitHub (mocked) — token must never be echoed
            fake_connect = MagicMock()
            fake_connect.__enter__.return_value = fake_connect
            fake_connect.get.side_effect = [
                MagicMock(status_code=200, json=lambda: {"login": "octocat"}, raise_for_status=lambda: None),
                MagicMock(status_code=200, json=lambda: {"permissions": {"push": True}}, raise_for_status=lambda: None),
                MagicMock(status_code=200, json=lambda: {"object": {"sha": "aaa111"}}, raise_for_status=lambda: None),
            ]
            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_connect):
                conn_resp = client.post(
                    "/api/v1/pipeline/github/connect",
                    json={
                        "github_token": "github_pat_mocktoken123456789",
                        "github_repo": "octocat/mlops-target",
                        "github_base_branch": "main",
                    },
                )
            assert conn_resp.status_code == 200
            assert "github_pat_" not in conn_resp.text
            assert conn_resp.json()["login"] == "octocat"
            cfg = client.get("/api/v1/pipeline/config").json()
            assert cfg["github_configured"] is True
            assert cfg["github_source"] == "ui"
            assert "github_pat_" not in json.dumps(cfg)

            # Deploy with CI/CD gate enabled -> locks download & complete
            fake_deploy = MagicMock()
            fake_deploy.__enter__.return_value = fake_deploy
            fake_deploy.get.return_value = MagicMock(
                status_code=200, json=lambda: {"object": {"sha": "aaa111"}}, raise_for_status=lambda: None
            )
            fake_deploy.put.return_value = MagicMock(
                status_code=201, json=lambda: {"commit": {"sha": "bbb222"}}, raise_for_status=lambda: None
            )
            fake_deploy.post.side_effect = [
                MagicMock(status_code=201, raise_for_status=lambda: None),
                MagicMock(
                    status_code=201,
                    json=lambda: {
                        "html_url": "https://github.com/octocat/mlops-target/pull/12",
                        "number": 12,
                        "head": {"sha": "bbb222"},
                    },
                    raise_for_status=lambda: None,
                ),
            ]
            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_deploy), \
                 patch("app.main._poll_ci_until_done", return_value=None):
                dep_resp = client.post(
                    f"/api/v1/pipeline/jobs/{job_id}/deploy",
                    json={"confirm": True, "gate_on_ci": True},
                )
            assert dep_resp.status_code == 200
            assert dep_resp.json()["status"] == "awaiting_ci"
            assert dep_resp.json()["ci_status"] == "pending"

            # Download and complete must be blocked (409) while CI is pending
            assert client.get(f"/api/v1/pipeline/jobs/{job_id}/download").status_code == 409
            assert client.post(
                f"/api/v1/pipeline/jobs/{job_id}/complete",
                json={"confirm": True, "merge_pr": True},
            ).status_code == 409

            # CI failure keeps gate closed
            fake_fail = MagicMock()
            fake_fail.__enter__.return_value = fake_fail
            fake_fail.get.return_value = MagicMock(
                status_code=200,
                json=lambda: {
                    "workflow_runs": [
                        {
                            "name": "CI/CD to Azure Container Apps",
                            "status": "completed",
                            "conclusion": "failure",
                            "head_sha": "bbb222",
                            "html_url": "https://github.com/octocat/mlops-target/actions/runs/1",
                        }
                    ]
                },
                raise_for_status=lambda: None,
            )
            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_fail):
                fail_ci = client.get(f"/api/v1/pipeline/jobs/{job_id}/ci-status")
            assert fail_ci.status_code == 200
            assert fail_ci.json()["ci_status"] == "failed"
            assert client.get(f"/api/v1/pipeline/jobs/{job_id}/download").status_code == 409

            # CI pass unlocks download AND squash-merge completion
            fake_pass = MagicMock()
            fake_pass.__enter__.return_value = fake_pass
            fake_pass.get.return_value = MagicMock(
                status_code=200,
                json=lambda: {
                    "workflow_runs": [
                        {
                            "name": "CI/CD to Azure Container Apps",
                            "status": "completed",
                            "conclusion": "success",
                            "head_sha": "bbb222",
                            "html_url": "https://github.com/octocat/mlops-target/actions/runs/2",
                        }
                    ]
                },
                raise_for_status=lambda: None,
            )
            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_pass):
                pass_ci = client.get(f"/api/v1/pipeline/jobs/{job_id}/ci-status")
            assert pass_ci.status_code == 200
            assert pass_ci.json()["ci_status"] == "passed"
            assert client.get(f"/api/v1/pipeline/jobs/{job_id}/download").status_code == 200

            fake_merge = MagicMock()
            fake_merge.__enter__.return_value = fake_merge
            fake_merge.put.return_value = MagicMock(
                status_code=200, json=lambda: {"merged": True}, raise_for_status=lambda: None
            )
            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_merge), \
                 patch("app.main._poll_main_deploy_until_done", return_value=None):
                comp = client.post(
                    f"/api/v1/pipeline/jobs/{job_id}/complete",
                    json={"confirm": True, "merge_pr": True},
                )
            assert comp.status_code == 200
            assert comp.json()["status"] == "deploying"
            assert "Squash-merged PR #12" in comp.json()["message"]

            client.post("/api/v1/pipeline/github/disconnect")
            assert client.get("/api/v1/pipeline/config").json()["github_configured"] is False
    finally:
        client.post("/api/v1/pipeline/github/disconnect")
        app.dependency_overrides.clear()


def test_multi_cloud_cicd_targets_ghcr_azure_aws(tmp_path: Path) -> None:
    ir = parse_notebook_bytes(SAMPLE_NB_PATH.read_bytes(), "sample_notebook.ipynb")
    result = refactor_notebook(
        ir,
        MockLLMClient(),
        app_name="multi-cloud-svc",
        deploy_targets=["ghcr", "azure", "aws"],
    )
    assert result.validation_passed is True
    assert result.judge_approved is True
    assert result.judge_score == 1.0

    cicd_text = result.files[".github/workflows/ci-cd.yml"]
    doc = yaml.safe_load(cicd_text)
    jobs = doc["jobs"]
    for job_name in (
        "test",
        "publish-ghcr",
        "build-and-push",
        "deploy",
        "build-and-push-aws",
        "deploy-aws",
    ):
        assert job_name in jobs
    assert jobs["publish-ghcr"]["permissions"]["packages"] == "write"
    assert jobs["build-and-push-aws"]["permissions"]["id-token"] == "write"
    assert jobs["deploy-aws"]["environment"] == "production"
    assert "aws-actions/configure-aws-credentials@v4" in cicd_text
    assert "Verify live /health endpoint" in cicd_text
    assert "AWS_SECRET_ACCESS_KEY" not in cicd_text
    assert "AZURE_CREDENTIALS" not in cicd_text

    # Judge must reject static AWS access keys
    bad_aws = dict(result.files)
    bad_aws[".github/workflows/ci-cd.yml"] = (
        "jobs:\n  deploy:\n    environment: production\n"
        "    permissions:\n      id-token: write\n"
        "    steps:\n      - uses: aws-actions/configure-aws-credentials@v4\n"
        "        with:\n          aws-access-key-id: AKIAEXAMPLE\n"
    )
    bad_verdict = judge_generated_project(ir, bad_aws)
    assert bad_verdict.approved is False
    assert any("OIDC" in f for f in bad_verdict.feedback)

    # API rejects unknown deploy target with 400
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        client = TestClient(app)
        with SAMPLE_NB_PATH.open("rb") as f:
            resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                data={"deploy_targets": "invalid_cloud"},
            )
        assert resp.status_code == 400
        assert "Unsupported deploy target" in resp.json()["detail"]
    finally:
        app.dependency_overrides.clear()


def test_pickle_static_inspection_and_upload_security(tmp_path: Path) -> None:
    import os
    import pickle
    import zlib
    import pandas as pd
    import pickle
    import zlib
    from src.ingestion.pickle_inspector import parse_pickle_bytes

    # 1. Malicious pickle payloads must be rejected WITHOUT executing
    class _Exploit:
        def __reduce__(self):
            return (os.system, ("echo SHOULD_NEVER_RUN",))

    class _EvalExploit:
        def __reduce__(self):
            return (eval, ("1+1",))

    for proto in (2, 4, 5):
        evil_bytes = pickle.dumps(_Exploit(), protocol=proto)
        with pytest.raises(NotebookIngestionError, match="forbidden executable global"):
            parse_pickle_bytes(evil_bytes, filename="evil.pkl")

    with pytest.raises(NotebookIngestionError, match="forbidden executable global"):
        parse_pickle_bytes(pickle.dumps(_EvalExploit(), protocol=4), filename="eval.pkl")

    # 2. Corrupt / empty payloads rejected
    with pytest.raises(NotebookIngestionError):
        parse_pickle_bytes(b"", filename="empty.pkl")
    with pytest.raises(NotebookIngestionError):
        parse_pickle_bytes(b"not a pickle", filename="bad.pkl")

    # 3. Real sklearn Pipeline .pkl (raw + zlib-compressed) inspected safely
    pd = pytest.importorskip("pandas")
    sklearn_lr = pytest.importorskip("sklearn.linear_model")
    sklearn_pipe = pytest.importorskip("sklearn.pipeline")
    sklearn_prep = pytest.importorskip("sklearn.preprocessing")
    LogisticRegression = sklearn_lr.LogisticRegression
    Pipeline = sklearn_pipe.Pipeline
    StandardScaler = sklearn_prep.StandardScaler
    X = pd.DataFrame({"open_close": [1.0, -1.0, 2.0, -2.0], "low_high": [-0.5, -1.0, -0.3, -2.0]})
    y = [1, 0, 1, 0]
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    pkl_bytes = pickle.dumps(pipe, protocol=4)

    ir = parse_pickle_bytes(pkl_bytes, filename="stock_model.pkl")
    assert ir.input_type == "pickle"
    assert ir.model_artifact_path == "models/model.pkl"
    assert "scikit-learn" in ir.detected_frameworks
    assert "open_close" in ir.feature_names_hint
    assert "low_high" in ir.feature_names_hint

    z_ir = parse_pickle_bytes(zlib.compress(pkl_bytes), filename="stock_model.pkl")
    assert "scikit-learn" in z_ir.detected_frameworks

    # 4. End-to-end upload via API (malicious blocked with 400, valid bundled byte-for-byte)
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        with TestClient(app) as client:
            bad_resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("evil.pkl", pickle.dumps(_Exploit(), protocol=4), "application/octet-stream")},
            )
            assert bad_resp.status_code == 400
            assert "forbidden executable global" in bad_resp.json()["detail"]

            ok_resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("stock_model.pkl", pkl_bytes, "application/octet-stream")},
                data={"deploy_targets": "ghcr,azure"},
            )
            assert ok_resp.status_code == 200
            data = ok_resp.json()
            job_id = data["job_id"]
            assert data["status"] == "completed"
            assert "models/model.pkl" in data["generated_files"]

            # Binary file preview returns metadata cleanly without 500
            meta_prev = client.get(f"/api/v1/pipeline/jobs/{job_id}/files/models/model.pkl")
            assert meta_prev.status_code == 200
            assert meta_prev.json()["is_binary"] is True
            assert meta_prev.json()["bytes"] == len(pkl_bytes)

            # ZIP bundles the exact .pkl bytes untouched
            zr = client.get(f"/api/v1/pipeline/jobs/{job_id}/download")
            assert zr.status_code == 200
            with zipfile.ZipFile(io.BytesIO(zr.content)) as zf:
                assert zf.read("models/model.pkl") == pkl_bytes
    finally:
        app.dependency_overrides.clear()


def test_multi_tenant_auth_byok_and_rate_limit(tmp_path: Path) -> None:
    from app.main import _api_limiter, _upload_limiter, _vault

    _vault.reset()
    _api_limiter.reset()
    _upload_limiter.reset()

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        auth_mode="required",
        allow_self_signup=True,
        admin_api_key="adm_supersecret_key",
        llm_api_key="",
        rate_limit_per_min=60,
        upload_rate_limit_per_min=5,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        with TestClient(app) as client:
            # Unauthenticated access blocked in required mode
            assert client.get("/api/v1/pipeline/jobs").status_code == 401
            with SAMPLE_NB_PATH.open("rb") as f:
                assert client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                ).status_code == 401

            # Register Tenant A and Tenant B
            reg_a = client.post("/api/v1/auth/register", json={"display_name": "Alice"})
            assert reg_a.status_code == 200
            key_a = reg_a.json()["api_key"]
            assert key_a.startswith("mlops_")

            reg_b = client.post("/api/v1/auth/register", json={"display_name": "Bob"})
            assert reg_b.status_code == 200
            key_b = reg_b.json()["api_key"]

            # Tenant A uploads a job
            with SAMPLE_NB_PATH.open("rb") as f:
                job_a = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    headers={"X-API-Key": key_a},
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                )
            assert job_a.status_code == 200
            job_id_a = job_a.json()["job_id"]

            # Tenant B cannot see, read, preview, or download Tenant A's job
            list_b = client.get("/api/v1/pipeline/jobs", headers={"X-API-Key": key_b}).json()
            assert all(j["job_id"] != job_id_a for j in list_b)
            assert client.get(f"/api/v1/pipeline/jobs/{job_id_a}", headers={"X-API-Key": key_b}).status_code == 403
            assert client.get(f"/api/v1/pipeline/jobs/{job_id_a}/download", headers={"X-API-Key": key_b}).status_code == 403
            assert client.get(f"/api/v1/pipeline/jobs/{job_id_a}/files/src/data.py", headers={"X-API-Key": key_b}).status_code == 403

            # Admin can see Tenant A's job
            assert client.get(f"/api/v1/pipeline/jobs/{job_id_a}", headers={"X-API-Key": "adm_supersecret_key"}).status_code == 200

            # BYOK LLM key is strictly isolated per tenant and never echoed
            conn = client.post(
                "/api/v1/auth/llm/connect",
                headers={"X-API-Key": key_a},
                json={"api_key": "gsk_tenantAsecret", "base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b"},
            )
            assert conn.status_code == 200
            assert "gsk_tenantAsecret" not in conn.text
            cfg_a = client.get("/api/v1/pipeline/config", headers={"X-API-Key": key_a}).json()
            cfg_b = client.get("/api/v1/pipeline/config", headers={"X-API-Key": key_b}).json()
            assert cfg_a["llm_source"] == "byok"
            assert cfg_b["llm_source"] is None
    finally:
        _vault.reset()
        _api_limiter.reset()
        _upload_limiter.reset()
        app.dependency_overrides.clear()


def test_project_zip_ingestion_and_security(tmp_path: Path) -> None:
    import os
    import pickle
    from src.ingestion.project_inspector import parse_project_zip_bytes

    # Valid multi-file zip (.ipynb + .py + requirements.txt)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("notebooks/exp.ipynb", SAMPLE_NB_PATH.read_bytes())
        zf.writestr("src/helpers.py", "import lightgbm\ndef clean_rows(df):\n    return df.dropna()\n")
        zf.writestr("requirements.txt", "scikit-learn==1.5.2\nlightgbm==4.5.0\n")
    ir, bins = parse_project_zip_bytes(buf.getvalue(), filename="big_project.zip")
    assert ir.input_type == "project_zip"
    assert "clean_rows" in ir.functions
    assert "lightgbm" in ir.detected_frameworks
    assert "scikit-learn" in ir.detected_frameworks
    assert bins == {}

    # Zip-slip traversal rejected
    evil_zip = io.BytesIO()
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.py", "print('pwn')")
    with pytest.raises(NotebookIngestionError, match="traversal"):
        parse_project_zip_bytes(evil_zip.getvalue(), filename="evil.zip")

    # Malicious .pkl inside .zip rejected
    class _Evil:
        def __reduce__(self):
            return (os.system, ("echo PWN",))

    pkl_zip = io.BytesIO()
    with zipfile.ZipFile(pkl_zip, "w") as zf:
        zf.writestr("models/bad.pkl", pickle.dumps(_Evil(), protocol=4))
    with pytest.raises(NotebookIngestionError, match="forbidden executable global"):
        parse_project_zip_bytes(pkl_zip.getvalue(), filename="bad_pkl.zip")

    # Upload via API works end to end
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("big_project.zip", buf.getvalue(), "application/zip")},
            )
            assert resp.status_code == 200
            assert resp.json()["status"] == "completed"
    finally:
        app.dependency_overrides.clear()


def test_observability_ready_metrics_and_request_id(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(app) as client:
            r = client.get("/ready")
            assert r.status_code == 200
            assert r.json()["status"] == "ready"
            assert r.json()["db_backend"] == "sqlite"
            assert r.json()["storage_backend"] == "local"
            assert r.json()["queue_backend"] == "thread"
            assert "X-Request-ID" in r.headers

            m = client.get("/metrics")
            assert m.status_code == 200
            assert "mlops_http_requests_total" in m.text
            assert "mlops_http_request_duration_seconds_count" in m.text
    finally:
        app.dependency_overrides.clear()


def test_object_store_local_azure_s3_and_traversal(tmp_path: Path) -> None:
    from src.packaging.object_store import (
        AzureBlobObjectStore,
        LocalObjectStore,
        S3ObjectStore,
        build_object_store,
    )

    local = LocalObjectStore(tmp_path / "objs")
    assert local.backend_name == "local"
    local.put_bytes("jobs/j1/out.zip", b"PKTEST", content_type="application/zip")
    assert local.exists("jobs/j1/out.zip") is True
    assert local.get_bytes("jobs/j1/out.zip") == b"PKTEST"
    local.delete("jobs/j1/out.zip")
    assert local.exists("jobs/j1/out.zip") is False
    with pytest.raises(ValueError, match="Unsafe object storage key"):
        local.put_bytes("../escape.bin", b"bad")

    # Fallback when backend credentials missing
    fb = build_object_store("azure", tmp_path, azure_connection_string=None)
    assert fb.backend_name == "local"

    # Mocked AzureBlobObjectStore
    fake_blob_client = MagicMock()
    fake_blob_client.download_blob.return_value.readall.return_value = b"AZDATA"
    fake_blob_client.exists.return_value = True
    fake_container = MagicMock()
    fake_container.exists.return_value = True
    fake_container.get_blob_client.return_value = fake_blob_client
    fake_service = MagicMock()
    fake_service.get_container_client.return_value = fake_container
    fake_blob_mod = MagicMock()
    fake_blob_mod.BlobServiceClient.from_connection_string.return_value = fake_service
    with patch("src.packaging.object_store.importlib.import_module", return_value=fake_blob_mod):
        az = AzureBlobObjectStore("DefaultEndpointsProtocol=https;AccountName=test;AccountKey=abc", "c")
        az.put_bytes("a/b.zip", b"AZDATA")
        assert az.backend_name == "azure"
        assert az.get_bytes("a/b.zip") == b"AZDATA"
        assert az.exists("a/b.zip") is True
        az.delete("a/b.zip")

    # Mocked S3ObjectStore
    fake_s3 = MagicMock()
    fake_s3.get_object.return_value = {"Body": io.BytesIO(b"S3DATA")}
    fake_boto3 = MagicMock()
    fake_boto3.client.return_value = fake_s3
    with patch("src.packaging.object_store.importlib.import_module", return_value=fake_boto3):
        s3 = S3ObjectStore("my-bucket", region="us-east-1")
        s3.put_bytes("k/v.bin", b"S3DATA")
        assert s3.backend_name == "s3"
        assert s3.get_bytes("k/v.bin") == b"S3DATA"
        assert s3.exists("k/v.bin") is True
        s3.delete("k/v.bin")


def test_job_store_postgres_mode_mocked(tmp_path: Path) -> None:
    from src.packaging.job_store import JobStore

    executed: list[tuple[str, tuple]] = []
    fake_cur = MagicMock()
    fake_cur.__enter__.return_value = fake_cur
    fake_cur.execute.side_effect = lambda sql, params=(): executed.append((sql, params))
    fake_cur.fetchone.return_value = {"?column?": 1}
    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.cursor.return_value = fake_cur
    fake_psycopg = MagicMock()
    fake_psycopg.connect.return_value = fake_conn
    fake_rows = MagicMock()
    fake_rows.dict_row = object()

    def _fake_import(name: str):
        return fake_psycopg if name == "psycopg" else fake_rows

    with patch("src.packaging.job_store.importlib.import_module", side_effect=_fake_import):
        store = JobStore(tmp_path / "ignored.db", database_url="postgresql://u:p@host:5432/db")
        assert store.backend_name == "postgres"
        assert store.ping() is True
        store.create_job("pgjob1", "nb.ipynb", owner_id="u_1")
        assert any("CREATE TABLE IF NOT EXISTS api_keys" in sql for sql, _ in executed)
        assert any("VALUES (%s, %s, %s, %s" in sql for sql, _ in executed)


def test_redis_queue_and_worker_execution(tmp_path: Path) -> None:
    from src.packaging.job_store import JobStore
    from src.packaging.object_store import LocalObjectStore
    from src.queue import RedisJobQueue
    from src.worker import process_queued_job

    class _FakeRedis:
        def __init__(self) -> None:
            self.items: list[tuple[str, str]] = []

        def rpush(self, key: str, value: str) -> None:
            self.items.append((key, value))

        def blpop(self, key: str, timeout: int = 0):
            return self.items.pop(0) if self.items else None

        def ping(self) -> bool:
            return True

    q = RedisJobQueue("redis://fake:6379/0", client=_FakeRedis())
    assert q.backend_name == "redis"
    assert q.ping() is True

    store = JobStore(tmp_path / "jobs.db")
    obj = LocalObjectStore(tmp_path / "objects")
    nb_bytes = SAMPLE_NB_PATH.read_bytes()
    obj.put_bytes("inputs/wjob1/sample_notebook.ipynb", nb_bytes)
    store.create_job("wjob1", "sample_notebook.ipynb", status="queued", owner_id="u_1")

    q.enqueue(
        {
            "job_id": "wjob1",
            "notebook_name": "sample_notebook.ipynb",
            "input_object_key": "inputs/wjob1/sample_notebook.ipynb",
            "app_name": "worker-svc",
            "deploy_targets": ["ghcr", "azure"],
        }
    )
    payload = q.dequeue(timeout_seconds=1)
    assert payload is not None

    process_queued_job(payload, store, obj, MockLLMClient(), tmp_path / "workspaces")
    rec = store.get_job("wjob1")
    assert rec is not None
    assert rec["status"] == "completed"
    assert obj.exists("jobs/wjob1/wjob1.zip") is True
    assert obj.exists("inputs/wjob1/sample_notebook.ipynb") is False


def test_download_falls_back_to_object_store(tmp_path: Path) -> None:
    import shutil
    from app.main import get_object_store
    from src.packaging.object_store import LocalObjectStore

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    obj = LocalObjectStore(tmp_path / "durable_store")
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    app.dependency_overrides[get_object_store] = lambda: obj
    try:
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                job_id = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                ).json()["job_id"]
            # Simulate scale-to-zero container wiping local workspace dir
            local_ws = test_settings.workspaces_dir / job_id
            zip_bytes = (local_ws / f"{job_id}.zip").read_bytes()
            obj.put_bytes(f"jobs/{job_id}/{job_id}.zip", zip_bytes, content_type="application/zip")
            shutil.rmtree(local_ws)

            dl = client.get(f"/api/v1/pipeline/jobs/{job_id}/download")
            assert dl.status_code == 200
            assert dl.content == zip_bytes
    finally:
        app.dependency_overrides.clear()


def test_encrypted_vault_persistence_judge_checks_and_delete(tmp_path: Path) -> None:
    import sqlite3
    from app.main import _vault, get_object_store
    from src.packaging.object_store import LocalObjectStore

    class _RemoteLikeStore(LocalObjectStore):
        @property
        def backend_name(self) -> str:
            return "azure"

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        auth_mode="required",
        allow_self_signup=True,
        llm_api_key="",
        secrets_encryption_key="test-passphrase-for-fernet-vault",
    )
    obj = _RemoteLikeStore(tmp_path / "remote_obj")
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    app.dependency_overrides[get_object_store] = lambda: obj

    try:
        with TestClient(app) as client:
            reg_a = client.post("/api/v1/auth/register", json={"display_name": "alice"}).json()
            reg_b = client.post("/api/v1/auth/register", json={"display_name": "bob"}).json()
            hdr_a = {"X-API-Key": reg_a["api_key"]}
            hdr_b = {"X-API-Key": reg_b["api_key"]}

            raw_secret = "mock_byok_value_not_plaintext_12345"
            c_resp = client.post(
                "/api/v1/auth/llm/connect",
                headers=hdr_a,
                json={"base_url": "https://api.example.com/v1", "model": "demo-m", "api_key": raw_secret},
            )
            assert c_resp.status_code == 200

            # Verify DB stores ciphertext only (never raw secret)
            conn = sqlite3.connect(str(test_settings.jobs_db_path))
            rows = conn.execute("SELECT ciphertext FROM tenant_secrets").fetchall()
            conn.close()
            assert len(rows) == 1
            assert raw_secret not in rows[0][0]

            # Simulate container restart wiping in-memory vault cache
            _vault.reset()
            cfg_a = client.get("/api/v1/pipeline/config", headers=hdr_a).json()
            assert cfg_a["secrets_mode"] == "encrypted_db"
            assert cfg_a["llm_configured"] is True
            assert cfg_a["llm_source"] == "byok"
            assert cfg_a["llm_model"] == "demo-m"

            # Verify snapshot exists and is a valid SQLite file
            snap = obj.get_bytes("system/jobs.db")
            assert snap is not None and snap.startswith(b"SQLite format 3\x00")

            # Upload job & verify all 14 structured judge checks are emitted
            with SAMPLE_NB_PATH.open("rb") as f:
                up = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    headers=hdr_a,
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                )
            assert up.status_code == 200
            body = up.json()
            job_id = body["job_id"]
            checks = body["diff_report"]["judge_checks"]
            assert len(checks) == 14
            assert all(c["passed"] is True for c in checks)

            # Cross-tenant delete blocked with 403
            assert client.delete(f"/api/v1/pipeline/jobs/{job_id}", headers=hdr_b).status_code == 403

            # Owner delete succeeds and cleans up workspace + DB
            del_resp = client.delete(f"/api/v1/pipeline/jobs/{job_id}", headers=hdr_a)
            assert del_resp.status_code == 200
            assert del_resp.json() == {"deleted": True, "job_id": job_id}
            assert not (test_settings.workspaces_dir / job_id).exists()
            assert client.get(f"/api/v1/pipeline/jobs/{job_id}", headers=hdr_a).status_code == 404

            # Disconnect removes encrypted secret from DB as well
            client.post("/api/v1/auth/llm/disconnect", headers=hdr_a)
            _vault.reset()
            assert client.get("/api/v1/pipeline/config", headers=hdr_a).json()["llm_configured"] is False
    finally:
        app.dependency_overrides.clear()


def test_atomic_sqlite_export_and_ci_snapshot(tmp_path: Path) -> None:
    from app.main import _snapshot_sqlite_to_object_store
    from src.packaging.job_store import JobStore
    from src.packaging.object_store import LocalObjectStore

    class _RemoteLikeStore(LocalObjectStore):
        @property
        def backend_name(self) -> str:
            return "azure"

    store = JobStore(tmp_path / "jobs.db")
    obj = _RemoteLikeStore(tmp_path / "remote")
    store.create_job("snap1", "nb.ipynb", status="queued", owner_id="u1")
    store.update_ci_state(
        job_id="snap1",
        status="awaiting_ci",
        current_stage="ci_cd",
        ci_status="pending",
        pr_number=3,
        append_log="ci_cd: waiting",
    )
    _snapshot_sqlite_to_object_store(store, obj)
    raw = obj.get_bytes("system/jobs.db")
    assert raw is not None and raw.startswith(b"SQLite format 3\x00")

    # Restore into a fresh DB path and confirm CI state survived
    restored_path = tmp_path / "restored.db"
    restored_path.write_bytes(raw)
    restored_store = JobStore(restored_path)
    rec = restored_store.get_job("snap1")
    assert rec is not None
    assert rec["status"] == "awaiting_ci"
    assert rec["pr_number"] == 3


def test_diagnose_failure_and_secret_scrubbing() -> None:
    from src.agent.debugger import diagnose_failure

    raw_log = """
    Authorization: Bearer supersecret_token_value_12345
    Key leak gsk_ABCDEF123456789012 and ghp_ZYXWVU123456789012
    Traceback (most recent call last):
      File "/home/runner/work/repo/repo/src/predict.py", line 14, in <module>
        x: Any = None
    NameError: name 'Any' is not defined
    FAILED tests/test_smoke.py::test_health
    """
    diag = diagnose_failure(raw_log, {"src/predict.py", "tests/test_smoke.py", "app/main.py"})
    assert diag.error_type == "NameError"
    assert "src/predict.py" in diag.failing_files
    assert "tests/test_smoke.py" in diag.failing_files
    assert "supersecret_token_value" not in diag.excerpt
    assert "gsk_ABCDEF" not in diag.excerpt
    assert "ghp_ZYXWVU" not in diag.excerpt
    assert "[REDACTED]" in diag.excerpt


def test_sandbox_debug_self_healing_loop_in_langgraph(tmp_path: Path) -> None:
    from src.agent.graph import get_pipeline_mermaid
    from src.agent.sandbox import SandboxResult

    assert "debug" in get_pipeline_mermaid()

    class _DebugMockLLM(MockLLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.debug_calls = 0

        def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
            if "Runtime Debugger Agent" in system_prompt:
                self.debug_calls += 1
                assert "NameError" in user_prompt
                return {
                    "src/predict.py": (
                        "from typing import Any\n"
                        "from pydantic import BaseModel\n\n"
                        "class PredictRequest(BaseModel):\n"
                        "    features: dict[str, Any]\n\n"
                        "class PredictResponse(BaseModel):\n"
                        "    prediction: float\n"
                    ),
                    # Attempted overwrite of protected file must be ignored
                    "Dockerfile": "FROM evil:latest\nUSER root\n",
                }
            return super().generate_json(system_prompt, user_prompt)

    llm = _DebugMockLLM()
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        enable_sandbox_verify=True,
        max_debug_retries=2,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: llm

    sandbox_calls = {"n": 0}

    def _fake_sandbox(files, image, timeout_seconds=60, binary_files=None):
        sandbox_calls["n"] += 1
        if sandbox_calls["n"] == 1:
            return SandboxResult(
                executed=True,
                passed=False,
                output='File "/workspace/src/predict.py", line 4\nNameError: name \'Any\' is not defined',
            )
        assert "from typing import Any" in files["src/predict.py"]
        return SandboxResult(executed=True, passed=True, output="2 passed in 0.12s")

    try:
        with patch("src.agent.graph.run_sandbox_smoke_tests", side_effect=_fake_sandbox):
            with TestClient(app) as client:
                with SAMPLE_NB_PATH.open("rb") as f:
                    resp = client.post(
                        "/api/v1/pipeline/upload?sync=true",
                        files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                        data={"enable_sandbox": "true"},
                    )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "completed"
        assert sandbox_calls["n"] == 2
        assert llm.debug_calls == 1
        dr = body["diff_report"]
        assert dr["sandbox_executed"] is True
        assert dr["sandbox_passed"] is True
        assert dr["debug_attempts"] == 1
        assert len(dr["debug_history"]) == 1
        entry = dr["debug_history"][0]
        assert entry["source"] == "sandbox"
        assert entry["error_type"] == "NameError"
        assert entry["patched_files"] == ["src/predict.py"]
        assert entry["resolved"] is True
        assert any("protected template" in w.lower() for w in dr["warnings"])
    finally:
        app.dependency_overrides.clear()


def test_github_ci_auto_debug_endpoint_and_branch_guard(tmp_path: Path) -> None:
    from src.packaging.git_ops import commit_files_to_branch

    with pytest.raises(ValueError, match="main/master"):
        commit_files_to_branch("ghp_tok", "acme/repo", "main", {"src/a.py": "x=1"}, "msg")

    class _CIDebugLLM(MockLLMClient):
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
            if "Runtime Debugger Agent" in system_prompt:
                return {
                    "src/predict.py": (
                        "from typing import Any\n"
                        "from pydantic import BaseModel\n\n"
                        "class PredictRequest(BaseModel):\n"
                        "    value: float\n\n"
                        "class PredictResponse(BaseModel):\n"
                        "    prediction: Any\n"
                    )
                }
            return super().generate_json(system_prompt, user_prompt)

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        github_token="ghp_mocktoken1234567890123456",
        github_repo="acme/mlops-repo",
        max_debug_retries=1,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: _CIDebugLLM()

    try:
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                job_id = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                ).json()["job_id"]

            from app.main import get_job_store
            store = get_job_store(test_settings)
            store.update_ci_state(
                job_id=job_id,
                status="ci_failed",
                current_stage="ci_failed",
                ci_status="failed",
                pr_number=9,
                branch_name="mlops/job-" + job_id,
                head_sha="oldsha",
                ci_gate_active=True,
            )

            with patch(
                "app.main.fetch_failed_ci_logs",
                return_value=("test", 'File "src/predict.py", line 3\nImportError: cannot import name X'),
            ), patch(
                "app.main.commit_files_to_branch",
                return_value="newsha123",
            ) as mock_commit, patch("app.main._poll_ci_until_done"):
                dbg = client.post(f"/api/v1/pipeline/jobs/{job_id}/ci-debug")

            assert dbg.status_code == 200
            data = dbg.json()
            assert data["status"] == "awaiting_ci"
            assert data["debug_attempt"] == 1
            assert data["error_type"] == "ImportError"
            assert data["patched_files"] == ["src/predict.py"]
            assert data["head_sha"] == "newsha123"
            mock_commit.assert_called_once()

            # Second attempt hits max_debug_retries=1 -> 409
            dbg2 = client.post(f"/api/v1/pipeline/jobs/{job_id}/ci-debug")
            assert dbg2.status_code == 409
    finally:
        app.dependency_overrides.clear()


class _MockLLMOpsClient:
    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        return {
            "src/llm_app.py": (
                "import os\n"
                "from pathlib import Path\n"
                "import yaml\n"
                "from src.guardrails import validate_input, validate_output\n"
                "from src.llm_observability import telemetry\n\n"
                "def load_prompt(name: str = 'default_assistant') -> dict:\n"
                "    data = yaml.safe_load(Path('prompts/registry.yaml').read_text(encoding='utf-8'))\n"
                "    return data['prompts'][name]\n\n"
                "def run_chat(user_message: str) -> dict:\n"
                "    g = validate_input(user_message)\n"
                "    if not g.allowed:\n"
                "        return {'blocked': True, 'flags': g.flags, 'reply': ''}\n"
                "    p = load_prompt()\n"
                "    model = os.getenv(p.get('model_env', 'LLM_MODEL'), 'gpt-4o-mini')\n"
                "    out = validate_output('Echo: ' + g.sanitized_text)\n"
                "    telemetry.record('default_assistant', p['version'], model, 20, 12, 18.5, ok=True)\n"
                "    return {'blocked': False, 'flags': g.flags, 'reply': out.sanitized_text}\n"
            ),
            "app/main.py": (
                "from contextlib import asynccontextmanager\n"
                "from fastapi import FastAPI\n"
                "from fastapi.responses import PlainTextResponse\n"
                "from pydantic import BaseModel, Field\n"
                "from src.llm_app import run_chat\n"
                "from src.llm_observability import telemetry\n\n"
                "class ChatRequest(BaseModel):\n"
                "    message: str = Field(..., min_length=1, max_length=4000)\n\n"
                "class ChatResponse(BaseModel):\n"
                "    blocked: bool\n"
                "    reply: str\n\n"
                "@asynccontextmanager\n"
                "async def lifespan(app: FastAPI):\n"
                "    yield\n\n"
                "app = FastAPI(lifespan=lifespan)\n\n"
                "@app.get('/health')\n"
                "def health():\n"
                "    return {'status': 'ok'}\n\n"
                "@app.get('/metrics', response_class=PlainTextResponse)\n"
                "def metrics():\n"
                "    return PlainTextResponse(telemetry.render_prometheus())\n\n"
                "@app.get('/monitor')\n"
                "def monitor():\n"
                "    return telemetry.summary()\n\n"
                "@app.post('/chat', response_model=ChatResponse)\n"
                "def chat(req: ChatRequest):\n"
                "    res = run_chat(req.message)\n"
                "    return ChatResponse(blocked=res['blocked'], reply=res['reply'])\n"
            ),
            "tests/test_smoke.py": (
                "from fastapi.testclient import TestClient\n"
                "from app.main import app\n\n"
                "def test_health_and_monitor():\n"
                "    c = TestClient(app)\n"
                "    assert c.get('/health').status_code == 200\n"
                "    assert c.get('/metrics').status_code == 200\n"
                "    assert c.get('/monitor').status_code == 200\n"
                "    assert c.post('/chat', json={}).status_code == 422\n"
            ),
        }


def test_llmops_pipeline_end_to_end_and_eval_suite(tmp_path: Path) -> None:
    import subprocess
    import sys

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: _MockLLMOpsClient()
    try:
        with TestClient(app) as client:
            g = client.get("/api/v1/pipeline/graph?mode=llmops")
            assert g.status_code == 200
            assert g.json()["mode"] == "llmops"
            assert "debug" in g.json()["mermaid"]

            py_agent = b"def ask(q: str) -> str:\n    return 'answer: ' + q\n"
            resp = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("rag_agent.py", py_agent, "text/x-python")},
                data={"pipeline_mode": "llmops", "app_name": "rag-svc", "deploy_targets": "ghcr,azure"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["pipeline_mode"] == "llmops"
            assert body["status"] == "completed"
            dr = body["diff_report"]
            assert dr["pipeline_mode"] == "llmops"
            assert dr["judge_approved"] is True
            assert dr["judge_score"] == 1.0
            assert len(dr["judge_checks"]) == 14
            assert all(c["passed"] is True for c in dr["judge_checks"])

            for expected in (
                "prompts/registry.yaml",
                "evals/eval_suite.py",
                "src/guardrails.py",
                "src/llm_observability.py",
                "monitoring/prometheus.yml",
                "monitoring/alerts.yml",
                ".github/workflows/ci-cd.yml",
            ):
                assert expected in body["generated_files"]

            repo_dir = test_settings.workspaces_dir / body["job_id"] / "repo"
            cicd = (repo_dir / ".github/workflows/ci-cd.yml").read_text(encoding="utf-8")
            assert "evals/eval_suite.py" in cicd
            eval_proc = subprocess.run(
                [sys.executable, str(repo_dir / "evals/eval_suite.py")],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            assert eval_proc.returncode == 0, eval_proc.stderr + eval_proc.stdout
            assert '"score": 1.0' in eval_proc.stdout

            job_info = client.get(f"/api/v1/pipeline/jobs/{body['job_id']}").json()
            assert job_info["pipeline_mode"] == "llmops"
    finally:
        app.dependency_overrides.clear()


def test_mlops_generated_monitoring_and_drift_detection(tmp_path: Path) -> None:
    import importlib.util

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                data = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                ).json()
            assert "src/monitoring.py" in data["generated_files"]
            assert "monitoring/prometheus.yml" in data["generated_files"]
            assert "monitoring/alerts.yml" in data["generated_files"]

            repo_dir = test_settings.workspaces_dir / data["job_id"] / "repo"
            alerts = (repo_dir / "monitoring/alerts.yml").read_text(encoding="utf-8")
            assert "FeatureDriftDetected" in alerts

            spec = importlib.util.spec_from_file_location("ml_mon", repo_dir / "src/monitoring.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            m = mod.MLOpsMonitor()
            m.set_baseline({"close": (100.0, 5.0)})
            assert m.record_prediction(12.0, ok=True, features={"close": 103.0}) == []
            assert m.record_prediction(14.0, ok=True, features={"close": 250.0}) == ["close"]
            assert m.summary()["drift_alerts_total"] == 1
    finally:
        app.dependency_overrides.clear()


def test_monitoring_summary_and_llm_telemetry(tmp_path: Path) -> None:
    from app.main import _metrics

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        _metrics.record_pipeline_run("mlops", "completed", judge_score=1.0, duration_s=4.2)
        _metrics.record_pipeline_run("llmops", "completed", judge_score=1.0, duration_s=3.8)
        _metrics.record_llm_call("gpt-4o-mini", 400, 150, 210.5, ok=True)
        with TestClient(app) as client:
            mon = client.get("/api/v1/monitoring/summary")
            assert mon.status_code == 200
            body = mon.json()
            assert body["mlops"]["runs_total"] >= 1
            assert body["llmops"]["runs_total"] >= 1
            assert body["llm_telemetry"]["total_tokens"] >= 550
            assert body["llm_telemetry"]["estimated_cost_usd"] > 0
            assert len(body["recent_llm_traces"]) >= 1

            prom = client.get("/metrics").text
            assert "mlops_llm_requests_total" in prom
            assert "mlops_llm_tokens_total" in prom
            assert "mlops_llm_estimated_cost_usd_total" in prom
            assert "mlops_pipeline_runs_total" in prom
    finally:
        app.dependency_overrides.clear()


def test_gcp_cicd_templates_mlops_and_llmops_and_static_cred_block(tmp_path: Path) -> None:
    import yaml
    from src.agent.judge import _check_cicd_yaml
    from src.agent.llmops_judge import _check_llmops_cicd

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        # 1) MLOps with all 4 targets (ghcr, azure, aws, gcp)
        app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                r = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                    data={"deploy_targets": "ghcr,azure,aws,gcp"},
                )
            assert r.status_code == 200
            yml = (test_settings.workspaces_dir / r.json()["job_id"] / "repo/.github/workflows/ci-cd.yml").read_text(encoding="utf-8")
            parsed = yaml.safe_load(yml)
            assert {"publish-ghcr", "build-and-push", "build-and-push-aws", "build-and-push-gcp", "deploy-gcp"} <= set(parsed["jobs"].keys())
            assert all("if" not in j for j in parsed["jobs"].values())
            assert "google-github-actions/auth@v2" in yml
            assert "google-github-actions/deploy-cloudrun@v2" in yml
            assert "GCP_WORKLOAD_IDENTITY_PROVIDER" in yml

        # 2) LLMOps with GCP
        app.dependency_overrides[get_llm_dependency] = lambda: _MockLLMOpsClient()
        with TestClient(app) as client:
            r2 = client.post(
                "/api/v1/pipeline/upload?sync=true",
                files={"file": ("agent.py", b"x=1\n", "text/x-python")},
                data={"pipeline_mode": "llmops", "deploy_targets": "ghcr,azure,aws,gcp"},
            )
            assert r2.status_code == 200
            yml2 = (test_settings.workspaces_dir / r2.json()["job_id"] / "repo/.github/workflows/ci-cd.yml").read_text(encoding="utf-8")
            parsed2 = yaml.safe_load(yml2)
            assert "deploy-gcp" in parsed2["jobs"]
            assert all("if" not in j for j in parsed2["jobs"].values())
            assert "evals/eval_suite.py" in yml2
            ci2 = (test_settings.workspaces_dir / r2.json()["job_id"] / "repo/.github/workflows/ci.yml").read_text(encoding="utf-8")
            parsed_ci2 = yaml.safe_load(ci2)
            assert set(parsed_ci2["jobs"].keys()) == {"test-and-eval", "docker-sandbox"}
            assert all("if" not in j for j in parsed_ci2["jobs"].values())

        # 3) Static GCP keys rejected by both judges
        bad_yml = "jobs:\n  d:\n    runs-on: ubuntu-latest\n    steps:\n      - uses: google-github-actions/auth@v2\n        with:\n          credentials_json: ${{ secrets.GCP_SA_KEY }}\n"
        assert _check_cicd_yaml(bad_yml) is not None
        assert _check_llmops_cicd(bad_yml) is not None
    finally:
        app.dependency_overrides.clear()


def test_cloud_accounts_link_mask_encrypt_and_isolate(tmp_path: Path) -> None:
    import sqlite3
    from app.main import _vault

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        auth_mode="required",
        allow_self_signup=True,
        secrets_encryption_key="cloud-test-encryption-key",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        with TestClient(app) as client:
            a = client.post("/api/v1/auth/register", json={"display_name": "tenant-a"}).json()
            b = client.post("/api/v1/auth/register", json={"display_name": "tenant-b"}).json()
            ha = {"X-API-Key": a["api_key"]}
            hb = {"X-API-Key": b["api_key"]}

            # Validation blocks malformed inputs
            assert client.post("/api/v1/cloud/accounts/azure", headers=ha, json={"tenant_id": "bad"}).status_code == 422
            assert client.post("/api/v1/cloud/accounts/aws", headers=ha, json={"role_arn": "not-an-arn", "ecr_repository": "r"}).status_code == 422
            assert client.post("/api/v1/cloud/accounts/gcp", headers=ha, json={"project_id": "INVALID"}).status_code == 422

            az_id = "11111111-2222-3333-4444-555555555555"
            assert client.post("/api/v1/cloud/accounts/azure", headers=ha, json={
                "tenant_id": az_id, "subscription_id": az_id, "client_id": az_id,
                "acr_name": "myregistry2026", "container_app_name": "my-app", "resource_group": "my-rg",
            }).status_code == 200
            assert client.post("/api/v1/cloud/accounts/aws", headers=ha, json={
                "role_arn": "arn:aws:iam::123456789012:role/gh-oidc",
                "region": "us-east-1", "ecr_repository": "mlops-svc",
            }).status_code == 200
            assert client.post("/api/v1/cloud/accounts/gcp", headers=ha, json={
                "project_id": "my-gcp-proj", "region": "us-central1",
                "workload_identity_provider": "projects/12345/locations/global/workloadIdentityPools/gh/providers/p1",
                "service_account_email": "gh@my-gcp-proj.iam.gserviceaccount.com",
                "artifact_registry_repo": "mlops-repo", "cloud_run_service": "mlops-svc",
            }).status_code == 200

            # DB stores ciphertext only
            conn = sqlite3.connect(str(test_settings.jobs_db_path))
            raw_rows = conn.execute("SELECT ciphertext FROM tenant_secrets").fetchall()
            conn.close()
            assert len(raw_rows) == 3
            assert all(az_id not in r[0] and "123456789012" not in r[0] for r in raw_rows)

            # Simulate restart clearing memory cache
            _vault.reset()
            acc_a = client.get("/api/v1/cloud/accounts", headers=ha)
            assert acc_a.status_code == 200
            assert az_id not in acc_a.text
            assert all(item["connected"] is True for item in acc_a.json()["accounts"])

            # Tenant B is completely isolated
            acc_b = client.get("/api/v1/cloud/accounts", headers=hb).json()["accounts"]
            assert all(item["connected"] is False for item in acc_b)

            # Unlink GCP
            assert client.delete("/api/v1/cloud/accounts/gcp", headers=ha).status_code == 200
            gcp_after = next(x for x in client.get("/api/v1/cloud/accounts", headers=ha).json()["accounts"] if x["provider"] == "gcp")
            assert gcp_after["connected"] is False
    finally:
        app.dependency_overrides.clear()


def test_sync_cloud_config_to_github_sealed_box() -> None:
    import base64
    from nacl.public import PrivateKey, SealedBox
    from src.packaging.git_ops import sync_cloud_config_to_github

    priv = PrivateKey.generate()
    pub_b64 = base64.b64encode(bytes(priv.public_key)).decode("utf-8")

    captured_secrets: dict[str, str] = {}
    captured_vars: dict[str, str] = {}

    fake = MagicMock()
    fake.__enter__.return_value = fake
    fake.get.return_value = MagicMock(status_code=200, json=lambda: {"key_id": "k1", "key": pub_b64}, raise_for_status=lambda: None)

    def _put(url, json=None):
        captured_secrets[url.rsplit("/", 1)[-1]] = json["encrypted_value"]
        return MagicMock(status_code=201, raise_for_status=lambda: None)

    def _post(url, json=None):
        if json["name"] == "GCP_REGION":
            return MagicMock(status_code=409)
        captured_vars[json["name"]] = json["value"]
        return MagicMock(status_code=201, raise_for_status=lambda: None)

    def _patch(url, json=None):
        captured_vars[json["name"]] = json["value"]
        return MagicMock(status_code=204, raise_for_status=lambda: None)

    fake.put.side_effect = _put
    fake.post.side_effect = _post
    fake.patch.side_effect = _patch

    with patch("src.packaging.git_ops.httpx.Client", return_value=fake):
        res = sync_cloud_config_to_github(
            "ghp_fake",
            "acme/repo",
            {"GCP_SERVICE_ACCOUNT": "gh@my-proj.iam.gserviceaccount.com"},
            {"GCP_PROJECT_ID": "my-proj", "GCP_REGION": "us-central1"},
        )

    assert res["secrets_synced"] == ["GCP_SERVICE_ACCOUNT"]
    assert res["variables_synced"] == ["GCP_PROJECT_ID", "GCP_REGION"]
    assert captured_vars == {"GCP_PROJECT_ID": "my-proj", "GCP_REGION": "us-central1"}
    decrypted = SealedBox(priv).decrypt(base64.b64decode(captured_secrets["GCP_SERVICE_ACCOUNT"])).decode("utf-8")
    assert decrypted == "gh@my-proj.iam.gserviceaccount.com"


def test_rbac_scoped_keys_and_audit_logs(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        auth_mode="required",
        allow_self_signup=True,
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        with TestClient(app) as client:
            owner = client.post("/api/v1/auth/register", json={"display_name": "org-owner"}).json()
            ho = {"X-API-Key": owner["api_key"]}
            assert owner["role"] == "owner"

            viewer = client.post("/api/v1/auth/keys", headers=ho, json={"display_name": "v1", "role": "viewer"}).json()
            dev = client.post("/api/v1/auth/keys", headers=ho, json={"display_name": "d1", "role": "developer"}).json()
            hv = {"X-API-Key": viewer["api_key"]}
            hd = {"X-API-Key": dev["api_key"]}

            # Viewer: read OK, mutations/audit/cloud/keys blocked (403)
            assert client.get("/api/v1/pipeline/jobs", headers=hv).status_code == 200
            assert client.get("/api/v1/monitoring/summary", headers=hv).status_code == 200
            with SAMPLE_NB_PATH.open("rb") as f:
                assert client.post("/api/v1/pipeline/upload?sync=true", headers=hv, files={"file": ("s.ipynb", f, "application/json")}).status_code == 403
            assert client.get("/api/v1/audit/logs", headers=hv).status_code == 403
            assert client.get("/api/v1/auth/keys", headers=hv).status_code == 403
            assert client.post("/api/v1/cloud/accounts/aws", headers=hv, json={}).status_code == 403

            # Developer: upload OK, cloud link & job delete blocked (403)
            with SAMPLE_NB_PATH.open("rb") as f:
                up = client.post("/api/v1/pipeline/upload?sync=true", headers=hd, files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")})
            assert up.status_code == 200
            job_id = up.json()["job_id"]
            assert client.post("/api/v1/cloud/accounts/aws", headers=hd, json={}).status_code == 403
            assert client.delete(f"/api/v1/pipeline/jobs/{job_id}", headers=hd).status_code == 403

            # Owner: audit trail JSON & CSV + revoke viewer key
            aud = client.get("/api/v1/audit/logs", headers=ho)
            assert aud.status_code == 200
            actions = {e["action"] for e in aud.json()["events"]}
            assert {"auth.register", "auth.key_created", "job.upload"} <= actions
            csv_resp = client.get("/api/v1/audit/logs?format=csv", headers=ho)
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.headers["content-type"]
            assert "job.upload" in csv_resp.text

            keys_list = client.get("/api/v1/auth/keys", headers=ho).json()["keys"]
            assert len(keys_list) == 3
            assert client.delete(f"/api/v1/auth/keys/{viewer['key_id']}", headers=ho).status_code == 200
            assert client.get("/api/v1/pipeline/jobs", headers=hv).status_code == 401
    finally:
        app.dependency_overrides.clear()


def test_billing_quota_enforcement_and_stripe_webhook(tmp_path: Path) -> None:
    import hashlib
    import hmac
    import json
    import time
    from app.main import get_job_store
    from src.billing import current_period_ym

    secret = "whsec_test_stripe_secret_123"
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        auth_mode="required",
        allow_self_signup=True,
        stripe_webhook_secret=secret,
        default_plan="free",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    try:
        with TestClient(app) as client:
            owner = client.post("/api/v1/auth/register", json={"display_name": "bill-co"}).json()
            ho = {"X-API-Key": owner["api_key"]}
            store = get_job_store(test_settings)
            store.increment_usage(owner["tenant_id"], "jobs_per_month", current_period_ym(), 30)

            with SAMPLE_NB_PATH.open("rb") as f:
                blocked = client.post("/api/v1/pipeline/upload?sync=true", headers=ho, files={"file": ("s.ipynb", f, "application/json")})
            assert blocked.status_code == 402

            # Invalid signature rejected
            payload = json.dumps({"data": {"object": {"customer": "cus_123", "metadata": {"tenant_id": owner["tenant_id"], "plan": "pro"}}}}).encode("utf-8")
            assert client.post("/api/v1/billing/webhook", content=payload, headers={"Stripe-Signature": "t=1,v1=bad"}).status_code == 400

            # Valid signed webhook upgrades tenant to pro
            ts = str(int(time.time()))
            sig = hmac.new(secret.encode("utf-8"), f"{ts}.".encode("utf-8") + payload, hashlib.sha256).hexdigest()
            wh = client.post("/api/v1/billing/webhook", content=payload, headers={"Stripe-Signature": f"t={ts},v1={sig}"})
            assert wh.status_code == 200
            assert client.get("/api/v1/billing/usage", headers=ho).json()["plan"] == "pro"

            with SAMPLE_NB_PATH.open("rb") as f:
                ok_resp = client.post("/api/v1/pipeline/upload?sync=true", headers=ho, files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")})
            assert ok_resp.status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_github_oauth_sso_and_retention_purge(tmp_path: Path) -> None:
    import sqlite3
    from app.main import get_job_store

    # 1) Unconfigured OAuth returns clean 503
    s_off = Settings(workspaces_dir=tmp_path / "ws1", jobs_db_path=tmp_path / "ws1/jobs.db", auth_mode="required", admin_api_key="adm_key_123", retention_days=7)
    app.dependency_overrides[get_settings] = lambda: s_off
    try:
        with TestClient(app) as client:
            assert client.get("/api/v1/auth/oauth/github/start", follow_redirects=False).status_code == 503
            u = client.post("/api/v1/auth/register", json={"display_name": "norm"}).json()
            assert client.delete("/api/v1/admin/retention/purge", headers={"X-API-Key": u["api_key"]}).status_code == 403

            store = get_job_store(s_off)
            store.create_job("oldjob1", "a.ipynb", status="completed", owner_id=u["tenant_id"])
            conn = sqlite3.connect(str(s_off.jobs_db_path))
            conn.execute("UPDATE jobs SET updated_at = '2020-01-01T00:00:00+00:00' WHERE job_id = 'oldjob1'")
            conn.commit()
            conn.close()
            purge = client.delete("/api/v1/admin/retention/purge", headers={"X-API-Key": "adm_key_123"})
            assert purge.status_code == 200
            assert purge.json()["purged_count"] == 1
    finally:
        app.dependency_overrides.clear()

    # 2) Configured OAuth redirects with CSRF state cookie
    s_on = Settings(
        workspaces_dir=tmp_path / "ws2",
        jobs_db_path=tmp_path / "ws2/jobs.db",
        github_oauth_client_id="cid123",
        github_oauth_client_secret="csec123",
    )
    app.dependency_overrides[get_settings] = lambda: s_on
    try:
        with TestClient(app) as client:
            r = client.get("/api/v1/auth/oauth/github/start", follow_redirects=False)
            assert r.status_code == 302
            assert "github.com/login/oauth/authorize" in r.headers["location"]
            assert "gh_oauth_state" in r.cookies
    finally:
        app.dependency_overrides.clear()


def test_publish_reuses_existing_branch_updates_sha_and_skips_unchanged(tmp_path: Path) -> None:
    import hashlib
    from src.packaging.git_ops import publish_workspace_to_github

    proj = tmp_path / "repo"
    proj.mkdir()
    unchanged_bytes = b"unchanged-content\n"
    changed_bytes = b"new-content\n"
    (proj / "same.txt").write_bytes(unchanged_bytes)
    (proj / "changed.txt").write_bytes(changed_bytes)
    same_blob_sha = hashlib.sha1(
        f"blob {len(unchanged_bytes)}\0".encode("ascii") + unchanged_bytes,
        usedforsecurity=False,
    ).hexdigest()

    put_calls: list[dict] = []
    fake_http = MagicMock()
    fake_http.__enter__.return_value = fake_http

    def fake_get(url: str, params=None):
        if url.endswith("/git/ref/heads/main"):
            return MagicMock(status_code=200, json=lambda: {"object": {"sha": "base000"}}, raise_for_status=lambda: None)
        if url.endswith("/git/ref/heads/mlops/job-retry"):
            return MagicMock(status_code=200, json=lambda: {"object": {"sha": "base000"}}, raise_for_status=lambda: None)
        if url.endswith("/contents/same.txt"):
            return MagicMock(status_code=200, json=lambda: {"sha": same_blob_sha}, raise_for_status=lambda: None)
        if url.endswith("/contents/changed.txt"):
            return MagicMock(status_code=200, json=lambda: {"sha": "oldfilesha999"}, raise_for_status=lambda: None)
        if url.endswith("/pulls"):
            return MagicMock(
                status_code=200,
                json=lambda: [{"html_url": "https://github.com/acme/repo/pull/42", "number": 42, "head": {"sha": "newsha"}}],
                raise_for_status=lambda: None,
            )
        return MagicMock(status_code=404, json=lambda: {}, raise_for_status=lambda: None)

    def fake_post(url: str, json=None):
        if url.endswith("/git/refs"):
            return MagicMock(status_code=422, json=lambda: {"message": "Reference already exists"})
        if url.endswith("/pulls"):
            return MagicMock(status_code=422, json=lambda: {"message": "A pull request already exists"})
        raise AssertionError(f"Unexpected POST {url}")

    def fake_put(url: str, json=None):
        put_calls.append({"url": url, "json": json})
        return MagicMock(status_code=200, json=lambda: {"commit": {"sha": "newsha"}}, raise_for_status=lambda: None)

    fake_http.get.side_effect = fake_get
    fake_http.post.side_effect = fake_post
    fake_http.put.side_effect = fake_put

    with patch("src.packaging.git_ops.httpx.Client", return_value=fake_http):
        res = publish_workspace_to_github(
            project_dir=proj,
            github_token="ghp_testtoken1234567890",
            github_repo="acme/repo",
            base_branch="main",
            branch_name="mlops/job-retry",
            pr_title="chore: retry",
        )

    assert res.pr_number == 42
    assert res.pr_url == "https://github.com/acme/repo/pull/42"
    assert len(put_calls) == 1
    assert put_calls[0]["url"].endswith("/contents/changed.txt")
    assert put_calls[0]["json"]["sha"] == "oldfilesha999"


def test_workspace_auto_restores_from_object_store_after_restart(tmp_path: Path) -> None:
    import shutil
    from app.main import get_object_store
    from src.packaging.object_store import LocalObjectStore

    class _RemoteLikeStore(LocalObjectStore):
        @property
        def backend_name(self) -> str:
            return "azure"

    obj = _RemoteLikeStore(tmp_path / "remote_obj")
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        github_token="ghp_mocktoken1234567890123456",
        github_repo="acme/mlops-repo",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()
    app.dependency_overrides[get_object_store] = lambda: obj

    try:
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                up = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                )
            assert up.status_code == 200
            job_id = up.json()["job_id"]
            zip_path = test_settings.workspaces_dir / job_id / f"{job_id}.zip"
            obj.put_bytes(f"jobs/{job_id}/{job_id}.zip", zip_path.read_bytes())

            # Simulate ephemeral container wipe after restart/rollout
            shutil.rmtree(test_settings.workspaces_dir / job_id)
            assert not (test_settings.workspaces_dir / job_id).exists()

            # File preview must auto-restore from object storage
            f_resp = client.get(f"/api/v1/pipeline/jobs/{job_id}/files/app/main.py")
            assert f_resp.status_code == 200
            assert "FastAPI" in f_resp.json()["content"]

            # Wipe again and verify /deploy also auto-restores
            shutil.rmtree(test_settings.workspaces_dir / job_id)
            fake_http = MagicMock()
            fake_http.__enter__.return_value = fake_http
            fake_http.get.return_value = MagicMock(
                status_code=200,
                json=lambda: {"object": {"sha": "abc123"}},
                raise_for_status=lambda: None,
            )
            fake_http.post.side_effect = [
                MagicMock(status_code=201, raise_for_status=lambda: None),
                MagicMock(
                    status_code=201,
                    json=lambda: {
                        "html_url": "https://github.com/acme/mlops-repo/pull/99",
                        "number": 99,
                        "head": {"sha": "deadbeef"},
                    },
                    raise_for_status=lambda: None,
                ),
            ]
            fake_http.put.return_value = MagicMock(
                status_code=201,
                json=lambda: {"commit": {"sha": "deadbeef"}},
                raise_for_status=lambda: None,
            )
            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_http):
                d_resp = client.post(
                    f"/api/v1/pipeline/jobs/{job_id}/deploy",
                    json={"confirm": True, "gate_on_ci": False},
                )
            assert d_resp.status_code == 200
            assert d_resp.json()["pr_number"] == 99
    finally:
        app.dependency_overrides.clear()


def test_deploy_creates_new_repo_and_routes_ci_status_to_it(tmp_path: Path) -> None:
    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        github_token="ghp_mocktoken1234567890123456",
        github_repo="acme/default-repo",
    )
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_llm_dependency] = lambda: MockLLMClient()

    try:
        with TestClient(app) as client:
            with SAMPLE_NB_PATH.open("rb") as f:
                job_id = client.post(
                    "/api/v1/pipeline/upload?sync=true",
                    files={"file": ("sample_notebook.ipynb", f, "application/x-ipynb+json")},
                ).json()["job_id"]

            bad = client.post(
                f"/api/v1/pipeline/jobs/{job_id}/deploy",
                json={"confirm": True, "create_new_repo": True, "new_repo_name": "bad/name with spaces"},
            )
            assert bad.status_code == 400

            seen_urls: list[str] = []
            fake_http = MagicMock()
            fake_http.__enter__.return_value = fake_http

            def fake_get(url: str, params=None):
                seen_urls.append(f"GET {url}")
                if url == "https://api.github.com/user":
                    return MagicMock(status_code=200, json=lambda: {"login": "acme"}, raise_for_status=lambda: None)
                if url.endswith("/git/ref/heads/main"):
                    return MagicMock(status_code=200, json=lambda: {"object": {"sha": "abc123"}}, raise_for_status=lambda: None)
                if url.endswith("/actions/runs"):
                    return MagicMock(
                        status_code=200,
                        json=lambda: {"workflow_runs": [{"name": "docker-sandbox", "status": "completed", "conclusion": "success", "html_url": "https://github.com/acme/brand-new-svc/actions/runs/1"}]},
                        raise_for_status=lambda: None,
                    )
                return MagicMock(status_code=404, json=lambda: {}, raise_for_status=lambda: None)

            def fake_post(url: str, json=None):
                seen_urls.append(f"POST {url}")
                if url == "https://api.github.com/user/repos":
                    return MagicMock(status_code=201, json=lambda: {"default_branch": "main"}, raise_for_status=lambda: None)
                if url.endswith("/git/refs"):
                    return MagicMock(status_code=201, raise_for_status=lambda: None)
                if url.endswith("/pulls"):
                    return MagicMock(
                        status_code=201,
                        json=lambda: {"html_url": "https://github.com/acme/brand-new-svc/pull/1", "number": 1, "head": {"sha": "def456"}},
                        raise_for_status=lambda: None,
                    )
                raise AssertionError(f"Unexpected POST {url}")

            fake_http.get.side_effect = fake_get
            fake_http.post.side_effect = fake_post
            fake_http.put.return_value = MagicMock(status_code=201, json=lambda: {"commit": {"sha": "def456"}}, raise_for_status=lambda: None)

            with patch("src.packaging.git_ops.httpx.Client", return_value=fake_http):
                d_resp = client.post(
                    f"/api/v1/pipeline/jobs/{job_id}/deploy",
                    json={
                        "confirm": True,
                        "gate_on_ci": False,
                        "create_new_repo": True,
                        "new_repo_name": "brand-new-svc",
                        "new_repo_private": True,
                    },
                )
                assert d_resp.status_code == 200
                data = d_resp.json()
                assert data["target_repo"] == "acme/brand-new-svc"
                assert data["pr_url"] == "https://github.com/acme/brand-new-svc/pull/1"

                ci_resp = client.get(f"/api/v1/pipeline/jobs/{job_id}/ci-status")
                assert ci_resp.status_code == 200
                assert ci_resp.json()["ci_status"] == "passed"

            assert "POST https://api.github.com/user/repos" in seen_urls
            assert any("repos/acme/brand-new-svc/actions/runs" in u for u in seen_urls)
    finally:
        app.dependency_overrides.clear()


def test_poll_ci_auto_merges_and_chains_to_deployed(tmp_path: Path) -> None:
    from app.main import _poll_ci_until_done
    from src.packaging.git_ops import CIStatusResult
    from src.packaging.job_store import JobStore

    store = JobStore(tmp_path / "jobs.db")
    store.create_job("am01", "nb.ipynb", status="awaiting_ci", owner_id="u1")
    store.update_ci_state(
        job_id="am01",
        status="awaiting_ci",
        current_stage="ci_cd",
        ci_status="pending",
        pr_number=5,
        branch_name="mlops/job-am01",
        head_sha="sha1",
        target_repo="acme/new-repo",
    )

    merge_calls: list[tuple[str, int]] = []

    def fake_status(token, repo, branch, head_sha=None, event=None):
        if event == "push":
            return CIStatusResult(ci_status="passed", summary=[{"name": "deploy", "status": "completed", "conclusion": "success"}], run_url="https://example/run/2")
        return CIStatusResult(ci_status="passed", summary=[{"name": "docker-sandbox", "status": "completed", "conclusion": "success"}], run_url="https://example/run/1")

    def fake_merge(github_token, github_repo, pr_number, commit_title=None):
        merge_calls.append((github_repo, pr_number))
        return {"sha": "mergesha999"}

    with (
        patch("app.main.get_branch_ci_status", side_effect=fake_status),
        patch(
            "app.main.get_latest_main_deploy_status",
            side_effect=lambda token, repo, base_branch="main", merge_sha=None: fake_status(
                token, repo, base_branch, head_sha=merge_sha, event="push"
            ),
        ),
        patch("app.main.merge_pull_request", side_effect=fake_merge),
    ):
        _poll_ci_until_done(
            job_id="am01",
            token="ghp_test",
            repo="acme/new-repo",
            branch_name="mlops/job-am01",
            head_sha="sha1",
            store=store,
            auto_debug=False,
            auto_merge_deploy=True,
            base_branch="main",
            pr_number=5,
            max_polls=2,
            interval_seconds=0.0,
        )

    assert merge_calls == [("acme/new-repo", 5)]
    rec = store.get_job("am01")
    assert rec is not None
    assert rec["status"] == "deployed"
    assert rec["ci_status"] == "passed"


def test_refresh_ci_status_syncs_live_main_deploy_and_never_reverts(tmp_path: Path) -> None:
    from app.main import get_job_store
    from src.packaging.git_ops import CIStatusResult
    from src.packaging.job_store import JobStore

    test_settings = Settings(
        workspaces_dir=tmp_path / "workspaces",
        jobs_db_path=tmp_path / "workspaces" / "jobs.db",
        github_token="ghp_test_token_12345",
        github_repo="acme/mlops-svc",
    )
    store = JobStore(test_settings.jobs_db_path)
    store.create_job("dep01", "nb.ipynb", status="deploying", owner_id="local")
    store.update_ci_state(
        job_id="dep01",
        status="deploying",
        current_stage="deploy",
        ci_status="deploying",
        pr_number=3,
        branch_name="mlops/job-dep01",
        head_sha="mergesha1",
        target_repo="acme/mlops-svc",
        ci_gate_active=False,
    )

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_job_store] = lambda: store
    try:
        with (
            patch("app.main.get_branch_ci_status") as mock_pr_ci,
            patch(
                "app.main.get_latest_main_deploy_status",
                return_value=CIStatusResult(
                    ci_status="pending",
                    summary=[{"name": "build-and-push", "status": "in_progress", "conclusion": ""}],
                    run_url="https://github.com/acme/mlops-svc/actions/runs/50",
                ),
            ) as mock_main,
            TestClient(app) as client,
        ):
            r1 = client.get("/api/v1/pipeline/jobs/dep01/ci-status")
            assert r1.status_code == 200
            assert r1.json()["status"] == "deploying"
            mock_pr_ci.assert_not_called()
            mock_main.assert_called_once()

        # Simulate user re-running failed main deploy directly on GitHub -> succeeds!
        store.update_ci_state(
            job_id="dep01", status="deploy_failed", current_stage="deploy_failed", ci_status="failed",
        )
        with (
            patch("app.main.get_branch_ci_status") as mock_pr_ci2,
            patch(
                "app.main.get_latest_main_deploy_status",
                return_value=CIStatusResult(
                    ci_status="passed",
                    summary=[{"name": "deploy", "status": "completed", "conclusion": "success"}],
                    run_url="https://github.com/acme/mlops-svc/actions/runs/50",
                ),
            ),
            TestClient(app) as client,
        ):
            r2 = client.get("/api/v1/pipeline/jobs/dep01/ci-status")
            assert r2.status_code == 200
            assert r2.json()["status"] == "deployed"
            assert r2.json()["ci_status"] == "passed"
            mock_pr_ci2.assert_not_called()

        # Once deployed, stays deployed without re-querying GitHub.
        with (
            patch("app.main.get_branch_ci_status") as mock_pr_ci3,
            patch("app.main.get_latest_main_deploy_status") as mock_main3,
            TestClient(app) as client,
        ):
            r3 = client.get("/api/v1/pipeline/jobs/dep01/ci-status")
            assert r3.status_code == 200
            assert r3.json()["status"] == "deployed"
            mock_pr_ci3.assert_not_called()
            mock_main3.assert_not_called()
    finally:
        app.dependency_overrides.clear()


def test_deploy_debug_fixes_ghcr_opens_pr_for_code_and_explains_oidc(tmp_path: Path) -> None:
    from app.main import get_job_store
    from app.schemas import DiffReport
    from src.packaging.job_store import JobStore

    ws_dir = tmp_path / "workspaces"
    repo_dir = ws_dir / "dd01" / "repo"
    (repo_dir / "app").mkdir(parents=True)
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "app" / "main.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n@app.get('/health')\ndef h():\n    return {'status': 'ok'}\n", encoding="utf-8")
    (repo_dir / "src" / "data.py").write_text("def load():\n    return []\n", encoding="utf-8")
    (repo_dir / "src" / "train.py").write_text("def train():\n    return 1\n", encoding="utf-8")
    (repo_dir / "src" / "predict.py").write_text("def pred():\n    return 1\n", encoding="utf-8")
    (repo_dir / "src" / "mlflow_utils.py").write_text("def log():\n    pass\n", encoding="utf-8")
    (repo_dir / "tests" / "test_smoke.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    (repo_dir / "requirements.txt").write_text("fastapi==0.115.5\n", encoding="utf-8")
    (repo_dir / "Dockerfile").write_text("FROM python:3.11-slim\nFROM python:3.11-slim\nUSER appuser\n", encoding="utf-8")
    (repo_dir / ".github" / "workflows").mkdir(parents=True)
    (repo_dir / ".github" / "workflows" / "ci-cd.yml").write_text(
        "jobs:\n  deploy:\n    environment: production\n    permissions:\n      id-token: write\n    steps:\n      - uses: azure/login@v2\n",
        encoding="utf-8",
    )

    test_settings = Settings(
        workspaces_dir=ws_dir,
        jobs_db_path=ws_dir / "jobs.db",
        github_token="ghp_test_token_12345",
        github_repo="acme/mlops-svc",
        max_debug_retries=4,
    )
    store = JobStore(test_settings.jobs_db_path)
    store.create_job("dd01", "nb.ipynb", status="deploy_failed", owner_id="local")
    diff = DiffReport(job_id="dd01", notebook_name="nb.ipynb", debug_attempts=0, debug_history=[])
    store.update_diff_report("dd01", diff)
    store.update_ci_state(
        job_id="dd01", status="deploy_failed", current_stage="deploy_failed",
        ci_status="failed", target_repo="acme/mlops-svc",
    )

    # Save job_meta.json so load_job_state works for code-patch case
    (ws_dir / "dd01" / "job_meta.json").write_text(
        json.dumps({"job_id": "dd01", "status": "deploy_failed", "stage_logs": [], "generated_files": ["app/main.py"]}),
        encoding="utf-8",
    )
    (ws_dir / "dd01" / "diff_report.json").write_text(diff.model_dump_json(indent=2), encoding="utf-8")

    class _FakeDebugLLM:
        is_configured = True
        def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
            return {
                "app/main.py": "from fastapi import FastAPI\napp = FastAPI()\n@app.get('/health')\ndef h():\n    return {'status': 'ok', 'v': 2}\n",
            }

    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_job_store] = lambda: store
    app.dependency_overrides[get_llm_dependency] = lambda: _FakeDebugLLM()
    try:
        # 1) GHCR denied -> enable write + rerun failed jobs -> deploying
        with (
            patch("app.main.fetch_failed_ci_logs", return_value=("publish-ghcr", "error from registry: denied")),
            patch("app.main.enable_actions_workflow_write", return_value=True) as mock_perm,
            patch("app.main.rerun_failed_workflow_jobs", return_value=(999, "https://github.com/acme/mlops-svc/actions/runs/999", "runsha9")) as mock_rerun,
            patch("app.main._poll_main_deploy_until_done"),
            TestClient(app) as client,
        ):
            r1 = client.post("/api/v1/pipeline/jobs/dd01/deploy-debug")
            assert r1.status_code == 200
            assert r1.json()["status"] == "deploying"
            assert r1.json()["error_type"] == "GHCRPermissions"
            mock_perm.assert_called_once()
            mock_rerun.assert_called_once()

        # 2) AADSTS700213 -> no blind rerun, clear OIDC trust message
        store.update_ci_state(job_id="dd01", status="deploy_failed", current_stage="deploy_failed", ci_status="failed")
        with (
            patch("app.main.fetch_failed_ci_logs", return_value=("build-and-push", "AADSTS700213: No matching federated identity record")),
            patch("app.main.rerun_failed_workflow_jobs") as mock_rerun2,
            TestClient(app) as client,
        ):
            r2 = client.post("/api/v1/pipeline/jobs/dd01/deploy-debug")
            assert r2.status_code == 200
            assert r2.json()["status"] == "deploy_failed"
            assert r2.json()["error_type"] == "AzureOIDCTrust"
            assert "AADSTS700213" in r2.json()["message"]
            mock_rerun2.assert_not_called()

        # 3) Code failure -> opens fix PR (never pushes directly to main) & chains auto-merge deploy
        store.update_ci_state(job_id="dd01", status="deploy_failed", current_stage="deploy_failed", ci_status="failed")
        with (
            patch("app.main.fetch_failed_ci_logs", return_value=("test", "TypeError: bad arg in app/main.py")),
            patch("app.main.open_fix_branch_pr", return_value=("fixsha1", 12, "https://github.com/acme/mlops-svc/pull/12")) as mock_pr,
            patch("app.main._poll_ci_until_done") as mock_poll,
            TestClient(app) as client,
        ):
            r3 = client.post("/api/v1/pipeline/jobs/dd01/deploy-debug")
            assert r3.status_code == 200
            assert r3.json()["status"] == "awaiting_ci"
            assert r3.json()["patched_files"] == ["app/main.py"]
            assert mock_pr.call_args.kwargs["branch_name"].startswith("mlops/deploy-fix-dd01-")
            assert mock_poll.called
            # auto_merge_deploy arg is positional index 10
            assert mock_poll.call_args.args[10] is True
    finally:
        app.dependency_overrides.clear()
