from typing import Any, Literal

from pydantic import BaseModel, Field

StageName = Literal[
    "loaded_data",
    "features",
    "split",
    "preprocessing",
    "model",
    "predictions",
    "metrics",
]
ORDERED_STAGES: tuple[StageName, ...] = (
    "loaded_data",
    "features",
    "split",
    "preprocessing",
    "model",
    "predictions",
    "metrics",
)
Verdict = Literal["MATCH", "MISMATCH", "INCONCLUSIVE"]


class ToleranceConfig(BaseModel):
    float_atol: float = Field(default=1e-6, ge=0.0)
    float_rtol: float = Field(default=1e-5, ge=0.0)
    prob_atol: float = Field(default=1e-5, ge=0.0)
    metric_atol: float = Field(default=1e-5, ge=0.0)


class NotebookMapping(BaseModel):
    """Variable names in the original notebook namespace corresponding to each stage."""

    loaded_data: str | None = "df"
    features: str | None = "X"
    target: str | None = "y"
    train_features: str | None = "X_train"
    test_features: str | None = "X_test"
    train_target: str | None = "y_train"
    test_target: str | None = "y_test"
    preprocessor: str | None = "scaler"
    model: str | None = "model"
    predictions: str | None = "y_pred"
    probabilities: str | None = "y_proba"
    metrics: str | None = "metrics"
    dataset_env_var: str = "DATA_PATH"


class RefactoredMapping(BaseModel):
    """Callable targets (`module.path:func_name`) inside the refactored repository."""

    load_data: str | None = None
    build_features: str | None = None
    split_data: str | None = None
    preprocess: str | None = None
    train_model: str | None = None
    predict: str | None = None
    evaluate: str | None = None
    # Fallback variable names if using a runner script instead of individual functions
    pipeline_entrypoint: str | None = None


class VerifierConfig(BaseModel):
    task_type: Literal["classification", "regression"] = "classification"
    seed: int = 42
    id_column: str | None = None
    target_column: str | None = "target"
    dataset_filename: str = "dataset.csv"
    tolerances: ToleranceConfig = Field(default_factory=ToleranceConfig)
    sandbox_image: str = "ipynb-mlops-verifier:local"
    timeout_seconds: int = Field(default=120, ge=5, le=600)
    memory_limit: str = "1g"
    cpus: str = "1"
    notebook: NotebookMapping = Field(default_factory=NotebookMapping)
    refactored: RefactoredMapping = Field(default_factory=RefactoredMapping)


class StageResult(BaseModel):
    stage: StageName
    status: Literal["MATCH", "MISMATCH", "INCONCLUSIVE", "SKIPPED"]
    details: str = ""
    diff_summary: dict[str, Any] = Field(default_factory=dict)
    example_rows: list[dict[str, Any]] = Field(default_factory=list)
    notebook_cell: int | None = None
    refactored_location: str | None = None
    likely_cause: str | None = None
    reordered_only: bool = False


class VerifierReport(BaseModel):
    verdict: Verdict
    deterministic: bool = True
    reason: str = ""
    stages: list[StageResult] = Field(default_factory=list)
    first_divergence: StageResult | None = None
    warnings: list[str] = Field(default_factory=list)
    environment: dict[str, str] = Field(default_factory=dict)
    config_summary: dict[str, Any] = Field(default_factory=dict)
    generated_at: str = ""
