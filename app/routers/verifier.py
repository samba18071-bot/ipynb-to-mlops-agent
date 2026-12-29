import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile
from fastapi.responses import HTMLResponse

from src.auth import TenantPrincipal
from src.config import Settings


def build_verifier_router(
    *,
    get_current_principal: Callable[..., Any],
    get_settings: Callable[..., Settings],
    require_scope: Callable[[TenantPrincipal, str], None],
    validate_job_id: Callable[[str], None],
) -> APIRouter:
    """Create the isolated Refactor Verifier APIRouter without circular app.main imports."""
    router = APIRouter(prefix="/api/v1/pipeline", tags=["verifier"])

    @router.post("/verify")
    async def verify_refactor_endpoint(
        notebook: UploadFile = File(...),
        refactored: UploadFile = File(...),
        dataset: UploadFile = File(...),
        config: UploadFile | None = File(default=None),
        principal: TenantPrincipal = Depends(get_current_principal),
        settings: Settings = Depends(get_settings),
    ) -> dict[str, object]:
        """Compare an original .ipynb against a refactored .zip strictly inside the isolated verifier container."""
        require_scope(principal, "jobs:run")
        from src.verifier.config_suggester import suggest_verifier_config
        from src.verifier.runner import load_verifier_config, verify_refactor

        verify_id = uuid.uuid4().hex[:12]
        v_dir = settings.workspaces_dir / "verifier" / verify_id
        v_dir.mkdir(parents=True, exist_ok=True)

        nb_name = notebook.filename or "original.ipynb"
        ref_name = refactored.filename or "refactored.zip"
        ds_name = Path(dataset.filename or "dataset.csv").name
        if not nb_name.lower().endswith(".ipynb"):
            raise HTTPException(status_code=400, detail="notebook must be an .ipynb file.")
        if not ref_name.lower().endswith(".zip"):
            raise HTTPException(status_code=400, detail="refactored must be a .zip archive.")

        max_bytes = 25 * 1024 * 1024
        nb_bytes = await notebook.read()
        ref_bytes = await refactored.read()
        ds_bytes = await dataset.read()
        if len(nb_bytes) > max_bytes or len(ref_bytes) > max_bytes or len(ds_bytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Uploaded verifier artifacts must each be <= 25 MB.")

        nb_path = v_dir / "original.ipynb"
        ref_path = v_dir / "refactored.zip"
        ds_path = v_dir / ds_name
        nb_path.write_bytes(nb_bytes)
        ref_path.write_bytes(ref_bytes)
        ds_path.write_bytes(ds_bytes)

        if config is not None and (config.filename or ""):
            cfg_ext = ".yaml" if (config.filename or "").lower().endswith((".yaml", ".yml")) else ".json"
            cfg_path = v_dir / f"config{cfg_ext}"
            cfg_path.write_bytes(await config.read())
            try:
                cfg = load_verifier_config(cfg_path)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid verifier config: {exc}") from exc
        else:
            cfg = suggest_verifier_config(nb_path)
        cfg = cfg.model_copy(update={"dataset_filename": ds_name})

        report = verify_refactor(
            notebook_path=nb_path,
            refactored_path=ref_path,
            dataset_path=ds_path,
            config=cfg,
            out_dir=v_dir,
        )
        return {
            "verify_id": verify_id,
            "report": report.model_dump(),
            "json_url": f"/api/v1/pipeline/verify/{verify_id}/report?format=json",
            "html_url": f"/api/v1/pipeline/verify/{verify_id}/report?format=html",
        }

    @router.get("/verify/{verify_id}/report")
    def get_verifier_report(
        verify_id: str,
        format: str = "html",
        settings: Settings = Depends(get_settings),
    ):
        """Serve stored JSON or HTML Refactor Verifier report (path-traversal safe)."""
        try:
            validate_job_id(verify_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        base = (settings.workspaces_dir / "verifier" / verify_id).resolve()
        if format == "json":
            target = base / "verifier_report.json"
            media = "application/json"
        else:
            target = base / "verifier_report.html"
            media = "text/html"
        if not target.exists():
            alt_base = (settings.workspaces_dir / verify_id / "verifier").resolve()
            target = alt_base / ("verifier_report.json" if format == "json" else "verifier_report.html")
            if not target.exists():
                raise HTTPException(status_code=404, detail="Verifier report not found.")
        text = target.read_text(encoding="utf-8")
        if format == "json":
            return Response(content=text, media_type=media)
        return HTMLResponse(content=text)

    return router
