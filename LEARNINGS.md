# LEARNINGS.md — Pipeline Engineering Rules

Lessons captured from real QA runs. Loaded into the MLOps and LLMOps generator prompts so future notebooks avoid repeating past failures.

## L001 — `src.mlflow_utils` export surface
- **Symptom:** Generated `src/predict.py` imported `from src.mlflow_utils import load_model` and crashed with `ImportError`.
- **Root cause:** Prompt did not state the exact exports of the deterministic `src/mlflow_utils.py` template.
- **Rule:** `src.mlflow_utils` ONLY exports `start_mlflow_run` and `log_training_summary`. Load saved models with `joblib.load` or `torch.load` lazily inside functions or FastAPI lifespan.

## L002 — MLflow `log_training_summary` call style
- **Symptom:** `TypeError` calling `log_training_summary(run, params=..., metrics=..., artifacts=[...])`.
- **Root cause:** Signature mismatch between generated `src/train.py` and `src/mlflow_utils.py`.
- **Rule:** Always use `with start_mlflow_run(experiment_name='...') as run:` followed by `log_training_summary(params={...}, metrics={...}, model=clf)` (omit `model=` for PyTorch and save `state_dict()` with `torch.save`).

## L003 — Pydantic v2 only
- **Symptom:** Warnings or failures from `@validator`, `@root_validator`, `conlist(min_items=...)`, `constr(regex=...)`.
- **Root cause:** LLM defaulted to deprecated Pydantic v1 APIs.
- **Rule:** Use Pydantic v2 only: `@field_validator` / `@model_validator` and `min_length` / `max_length` / `pattern`.

## L004 — FastAPI `422` validation before model access
- **Symptom:** Sending an empty/invalid JSON body to `POST /predict` returned `503` instead of `422`.
- **Root cause:** Model loading occurred inside a FastAPI dependency (`Depends(get_model)`) before body validation finished.
- **Rule:** Use Pydantic request models as endpoint parameters and retrieve the model via `getattr(app.state, 'model', None)` inside the handler body; raise `HTTPException(503)` only when the artifact is missing after validation passes.

## L005 — No module-import-time model loading or missing imports
- **Symptom:** `FileNotFoundError`, `NameError: name 'Any' is not defined`, or `ImportError` during `pytest` collection.
- **Root cause:** Generated code loaded `models/model.pkl` at import time or omitted `from typing import Any`.
- **Rule:** Never load models or heavy frameworks (`torch`, `cv2`, `tensorflow`) at module import time. Always import every typing annotation (`Any`, `Optional`, `Dict`, `List`) used in the file.

## L006 — Self-contained sklearn / synthetic datasets
- **Symptom:** `train()` crashed with `FileNotFoundError: data/...csv` on notebooks that used `load_iris`, `make_classification`, etc.
- **Root cause:** Generator assumed every notebook reads an external CSV.
- **Rule:** Only read `DATA_PATH` when the notebook actually reads an external CSV/Parquet file; otherwise reproduce the exact sklearn built-in or synthetic dataset loader in `src/data.py`.

## L007 — `sklearn 1.9+` MLflow `skops_trusted_types`
- **Symptom:** `mlflow.sklearn.log_model` failed on host `sklearn 1.9+` with untrusted type `sklearn.tree._tree.Tree`.
- **Root cause:** Newer MLflow/skops requires explicit allowlisting of tree node types.
- **Rule:** Pass `skops_trusted_types=["sklearn.tree._tree.Tree"]` when supported by `inspect.signature(mlflow.sklearn.log_model)`.

## L008 — Corrupted `SyntaxError` lines during repair
- **Symptom:** Repeated repair attempts echoed a malformed line such as `class predict(cls, Any, request: PredictionRequest):`.
- **Root cause:** Small models patched around broken lines instead of rewriting the file cleanly.
- **Rule:** When a file fails AST parsing with `SyntaxError`, rewrite that entire Python file cleanly from scratch.

## L009 — LLMOps template API names
- **Symptom:** `ImportError` importing `src.llm_observability.telemetry` as a package submodule.
- **Root cause:** `src/llm_observability.py` and `src/guardrails.py` are single modules, not packages.
- **Rule:** Import `from src.llm_observability import telemetry` and `from src.guardrails import validate_input, validate_output`.

## L010 — Markdown code fences inside JSON file values
- **Symptom:** `SyntaxError` at line 1 from literal ```` ```python ```` wrapping a generated file string.
- **Root cause:** Some OpenAI-compatible models wrap individual JSON string values in markdown fences.
- **Rule:** Always strip surrounding markdown code fences from JSON string values in `_parse_json_object` before AST validation.

## L011 — Zero-skip split CI/CD workflows and GHCR target
- **Symptom:** PR runs showed skipped deploy jobs, or `publish-ghcr` pushed to the wrong owner/image path.
- **Root cause:** Single workflow mixed `pull_request` with `push: main` `if:` guards; LLMOps template used `${OWNER}/${IMAGE_NAME}`.
- **Rule:** Keep PR verification in `.github/workflows/ci.yml` and `main`/dispatch deployment in `.github/workflows/ci-cd.yml` with zero `if:` skip guards; push GHCR images to lowercase `ghcr.io/${{ github.repository }}`.

## L012 — Never deploy broken PRs or revert `deploying` to `ci_passed`
- **Symptom:** Progress bounced `95% -> 88%` after clicking Merge PR & Deploy, or `Deploy Failed` stayed stuck after a manual GitHub re-run.
- **Root cause:** `refresh_ci_status` queried the old PR branch for `deploying` jobs and ignored live `main` re-runs.
- **Rule:** Route `deploying` and `deploy_failed` status checks strictly to `get_latest_main_deploy_status` on `main` (deduplicating to the newest run per workflow).

## L013 — FastAPI lifespan instead of `@app.on_event`
- **Symptom:** Deprecation warnings / Judge rejections for `@app.on_event("startup")`.
- **Root cause:** Deprecated FastAPI lifecycle hook emitted by models trained on older examples.
- **Rule:** Always use `@asynccontextmanager async def lifespan(app: FastAPI): yield`.

## L014 — Edge-case notebooks must fail cleanly and never execute on host
- **Symptom:** Empty, markdown-only, broken-syntax, or raising notebooks could crash ingestion or execute untrusted code.
- **Root cause:** Missing guards or naive `exec()` on uploaded content.
- **Rule:** Parse `.ipynb` exclusively via `nbformat` + AST/regex fallback; reject empty/markdown-only notebooks with `NotebookIngestionError` (HTTP 400); strip `outputs` and `execution_count` completely.

## L015 — `parse_pickle_bytes` return type in LLMOps graph
- **Symptom:** Uploading a `.pkl` in LLMOps mode crashed unpacking `ir, binary_files = parse_pickle_bytes(...)`.
- **Root cause:** `parse_pickle_bytes` returns `NotebookIR` directly, not a 2-tuple.
- **Rule:** Assign `ir = parse_pickle_bytes(...)` and explicitly attach `binary_files["models/model.pkl"] = state["raw_bytes"]` in both MLOps and LLMOps graphs.

## L016 — Joblib protocol-5 framed `.pkl` inspection
- **Symptom:** Real sklearn artifacts saved via `joblib.dump()` failed `pickletools.genops()` with `opcode b'\x01' unknown`.
- **Root cause:** `joblib.numpy_pickle.NumpyArrayWrapper` interleaves raw aligned numpy array bytes between pickle protocol-5 `FRAME` chunks.
- **Rule:** Walk joblib streams frame-by-frame (`\x95 <uint64>`), skipping raw array payloads while sharing memo/global state across every frame so forbidden globals anywhere in the file are still rejected. Never unpickle untrusted artifacts.
