"""FastAPI REST v1 server for DocFlow: pure document preparation & versioned packaging service."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import tempfile
from typing import Any
from uuid import UUID

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from docflow.core.runtime import RuntimeBundle, build_runtime_from_env, load_tokens_from_env
from docflow.domain.acl import AccessDeniedError
from docflow.domain.models import Principal, StrictModel
from docflow.packaging.models import (
    PackageManifest,
    ProblemDetail,
    ProcessingJobRecord,
    ProcessingProfile,
    SourceListResponse,
    SourceRecord,
)
from docflow.packaging.service import PackageServiceError, SourcePackageService
from docflow.security.upload_guard import FileSecurityError


class CreateProcessingJobRequest(StrictModel):
    profile: ProcessingProfile = "adaptive"
    force_reprocess: bool = False


DEFAULT_DEV_TOKENS: dict[str, Principal] = {
    "dev-tenant-a-admin": Principal(
        subject_id="alice",
        tenant_id="tenant_a",
        roles=["admin", "engineer", "reader"],
        allowed_classifications=["public", "synthetic", "internal", "confidential"],
    ),
    "dev-tenant-a-reader": Principal(
        subject_id="bob",
        tenant_id="tenant_a",
        roles=["reader"],
        allowed_classifications=["public", "synthetic", "internal"],
    ),
    "dev-tenant-b-admin": Principal(
        subject_id="charlie",
        tenant_id="tenant_b",
        roles=["admin", "engineer", "reader"],
        allowed_classifications=["public", "synthetic", "internal", "confidential"],
    ),
}


def create_app(
    token_registry: dict[str, Principal] | None = None,
    package_service: SourcePackageService | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        managed_runtime: RuntimeBundle | None = None
        if getattr(app_instance.state, "package_service", None) is None:
            managed_runtime = await build_runtime_from_env()
            app_instance.state.package_service = managed_runtime.package_service
            app_instance.state.runtime = managed_runtime
        try:
            yield
        finally:
            if managed_runtime is not None:
                await managed_runtime.close()

    app = FastAPI(
        title="DocFlow Document Preparation & Packaging API",
        version="0.3.0",
        description="Deterministic PDF/Image layout & OCR preparation service exporting immutable versioned packages for RAG consumers.",
        lifespan=lifespan,
    )

    if package_service is not None:
        app.state.package_service = package_service

    if token_registry is not None:
        app.state.tokens = token_registry
    else:
        if os.getenv("DOCFLOW_LOCAL_DEV") is None and not os.getenv("DOCFLOW_TOKENS_FILE"):
            app.state.tokens = dict(DEFAULT_DEV_TOKENS)
        else:
            app.state.tokens = load_tokens_from_env(DEFAULT_DEV_TOKENS)

    @app.exception_handler(AccessDeniedError)
    async def _on_access_denied(request: Request, exc: AccessDeniedError) -> JSONResponse:
        problem = ProblemDetail(
            type="https://docflow.local/problems/access_denied",
            title="Access denied",
            status=403,
            code="ACCESS_DENIED",
            detail=str(exc),
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=403, content=problem.model_dump(mode="json"), media_type="application/problem+json")

    @app.exception_handler(FileSecurityError)
    async def _on_file_sec(request: Request, exc: FileSecurityError) -> JSONResponse:
        problem = ProblemDetail(
            type=f"https://docflow.local/problems/{exc.code.lower()}",
            title="File security validation failed",
            status=422,
            code=exc.code,
            detail=str(exc),
            instance=str(request.url.path),
        )
        return JSONResponse(status_code=422, content=problem.model_dump(mode="json"), media_type="application/problem+json")

    @app.exception_handler(PackageServiceError)
    async def _pkg_error_handler(request: Request, exc: PackageServiceError) -> JSONResponse:
        problem = ProblemDetail(
            type=f"https://docflow.local/problems/{exc.code.lower()}",
            title=exc.title,
            status=exc.status,
            code=exc.code,
            detail=exc.detail,
            instance=str(request.url.path),
        )
        return JSONResponse(
            status_code=exc.status,
            content=problem.model_dump(mode="json"),
            media_type="application/problem+json",
        )

    def _get_package_service(request: Request) -> SourcePackageService:
        ps: SourcePackageService | None = getattr(request.app.state, "package_service", None)
        if ps is None:
            pkg_root = Path(os.getenv("DOCFLOW_PACKAGES_DIR", str(Path(tempfile.gettempdir()) / "docflow_packages")))
            ps = SourcePackageService(storage_dir=pkg_root)
            request.app.state.package_service = ps
        return ps

    async def get_principal(authorization: str = Header(default="")) -> Principal:
        if not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Bearer kimlik doğrulama jetonu gerekli.")
        raw_token = authorization[len("Bearer ") :].strip()
        principal = app.state.tokens.get(raw_token)
        if principal is None:
            raise HTTPException(status_code=401, detail="Geçersiz kimlik doğrulama jetonu.")
        return principal

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {"ok": True, "service": "docflow", "version": "0.3.0"}

    @app.get("/readyz")
    async def readyz(request: Request) -> JSONResponse:
        ps = _get_package_service(request)
        ok = ps.storage_dir.exists()
        return JSONResponse({"ready": ok, "service": "docflow"}, status_code=200 if ok else 503)

    @app.post("/v1/sources", status_code=201, response_model=SourceRecord)
    async def upload_source_endpoint(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
        classification: str = Form("internal"),
        metadata_json: str = Form("{}"),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(get_principal),
    ) -> SourceRecord:
        ps = _get_package_service(request)
        try:
            meta = json.loads(metadata_json) if metadata_json.strip() else {}
            if not isinstance(meta, dict):
                raise ValueError("metadata_json must be a JSON object")
        except Exception as exc:
            raise PackageServiceError(
                status=422,
                code="INVALID_METADATA",
                title="Invalid metadata JSON",
                detail=str(exc),
            ) from exc

        data = await file.read()
        rec, created = ps.register_source(
            principal=principal,
            filename=file.filename or "upload.pdf",
            content=data,
            declared_mime=file.content_type if file.content_type not in (None, "application/octet-stream") else None,
            classification=classification,
            metadata=meta,
            idempotency_key=idempotency_key,
        )
        response.status_code = 201 if created else 200
        response.headers["Location"] = f"/v1/sources/{rec.source_id}"
        return rec

    @app.get("/v1/sources", response_model=SourceListResponse)
    async def list_sources_endpoint(
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        principal: Principal = Depends(get_principal),
    ) -> SourceListResponse:
        ps = _get_package_service(request)
        return ps.list_sources(principal, limit=limit, offset=offset)

    @app.get("/v1/sources/{source_id}", response_model=SourceRecord)
    async def get_source_endpoint(
        source_id: UUID,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> SourceRecord:
        ps = _get_package_service(request)
        return ps.get_source(principal, source_id)

    @app.post("/v1/sources/{source_id}/processing-jobs", status_code=202, response_model=ProcessingJobRecord)
    async def create_processing_job_endpoint(
        source_id: UUID,
        body: CreateProcessingJobRequest,
        background_tasks: BackgroundTasks,
        request: Request,
        response: Response,
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(get_principal),
    ) -> ProcessingJobRecord:
        ps = _get_package_service(request)
        job, created = ps.create_processing_job(
            principal=principal,
            source_id=source_id,
            profile=body.profile,
            force_reprocess=body.force_reprocess,
            idempotency_key=idempotency_key,
        )
        if created:
            background_tasks.add_task(ps.execute_job, job.job_id)
        response.headers["Location"] = f"/v1/processing-jobs/{job.job_id}"
        return job

    @app.get("/v1/processing-jobs/{job_id}", response_model=ProcessingJobRecord)
    async def get_processing_job_endpoint(
        job_id: UUID,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> ProcessingJobRecord:
        ps = _get_package_service(request)
        return ps.get_job(principal, job_id)

    @app.get("/v1/packages/{package_id}", response_model=PackageManifest)
    async def get_package_endpoint(
        package_id: UUID,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> PackageManifest:
        ps = _get_package_service(request)
        return ps.get_package(principal, package_id)

    @app.get("/v1/packages/{package_id}/files/{filename}")
    async def get_package_file_endpoint(
        package_id: UUID,
        filename: str,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> Response:
        ps = _get_package_service(request)
        content, media_type = ps.get_package_file_bytes(principal, package_id, filename)
        return Response(content=content, media_type=media_type)

    @app.get("/v1/sources/{source_id}/pages/{page_number}/preview")
    async def get_source_page_preview_endpoint(
        source_id: UUID,
        page_number: int,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> Response:
        ps = _get_package_service(request)
        png = ps.render_page_preview(principal, source_id, page_number)
        return Response(content=png, media_type="image/png")

    @app.delete("/v1/sources/{source_id}", status_code=204)
    async def delete_source_endpoint(
        source_id: UUID,
        request: Request,
        principal: Principal = Depends(get_principal),
    ) -> Response:
        ps = _get_package_service(request)
        ps.delete_source(principal, source_id)
        return Response(status_code=204)

    ui_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
    if ui_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dist), html=True), name="ui")

    return app


app = create_app()
