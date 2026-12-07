"""Typed async HTTP client for DocFlow's pure document-preparation & packaging REST v1 API."""

from __future__ import annotations

import hashlib
import json
from typing import Any
from uuid import UUID

import httpx

from docflow.packaging.models import (
    PackageChunk,
    PackageElement,
    PackageManifest,
    ProcessingJobRecord,
    ProcessingProfile,
    SourceListResponse,
    SourceRecord,
)


class DocFlowClientError(RuntimeError):
    def __init__(self, status_code: int, detail: str, code: str | None = None):
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.code = code


class DocFlowClient:
    """Versioned typed HTTP client for DocFlow `/v1/sources`, `/v1/processing-jobs`, and `/v1/packages`."""

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:14000",
        bearer_token: str,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            transport=transport,
            headers={"Authorization": f"Bearer {bearer_token}"},
        )

    async def __aenter__(self) -> DocFlowClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()

    async def close(self) -> None:
        await self._client.aclose()

    def _raise_for_error(self, resp: httpx.Response) -> None:
        if resp.is_success:
            return
        try:
            body = resp.json()
            detail = str(body.get("detail", resp.text))
            code = body.get("code")
        except Exception:
            detail = resp.text
            code = None
        raise DocFlowClientError(resp.status_code, detail, code=code)

    async def healthz(self) -> dict[str, Any]:
        r = await self._client.get("/healthz")
        self._raise_for_error(r)
        return dict(r.json())

    async def upload_source(
        self,
        *,
        filename: str,
        content: bytes,
        mime_type: str = "application/pdf",
        classification: str = "internal",
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> SourceRecord:
        headers: dict[str, str] = {}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        r = await self._client.post(
            "/v1/sources",
            headers=headers,
            files={"file": (filename, content, mime_type)},
            data={"classification": classification, "metadata_json": json.dumps(metadata or {})},
        )
        self._raise_for_error(r)
        return SourceRecord(**r.json())

    async def list_sources(self, *, limit: int = 50, offset: int = 0) -> SourceListResponse:
        r = await self._client.get(f"/v1/sources?limit={limit}&offset={offset}")
        self._raise_for_error(r)
        return SourceListResponse(**r.json())

    async def get_source(self, source_id: UUID) -> SourceRecord:
        r = await self._client.get(f"/v1/sources/{source_id}")
        self._raise_for_error(r)
        return SourceRecord(**r.json())

    async def delete_source(self, source_id: UUID) -> None:
        r = await self._client.delete(f"/v1/sources/{source_id}")
        self._raise_for_error(r)

    async def create_processing_job(
        self,
        source_id: UUID,
        *,
        profile: ProcessingProfile = "adaptive",
        force_reprocess: bool = False,
        idempotency_key: str | None = None,
    ) -> ProcessingJobRecord:
        headers: dict[str, str] = {}
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        r = await self._client.post(
            f"/v1/sources/{source_id}/processing-jobs",
            headers=headers,
            json={"profile": profile, "force_reprocess": force_reprocess},
        )
        self._raise_for_error(r)
        return ProcessingJobRecord(**r.json())

    async def get_processing_job(self, job_id: UUID) -> ProcessingJobRecord:
        r = await self._client.get(f"/v1/processing-jobs/{job_id}")
        self._raise_for_error(r)
        return ProcessingJobRecord(**r.json())

    async def get_package_manifest(self, package_id: UUID) -> PackageManifest:
        r = await self._client.get(f"/v1/packages/{package_id}")
        self._raise_for_error(r)
        return PackageManifest(**r.json())

    async def download_verified_package(
        self,
        package_id: UUID,
    ) -> tuple[PackageManifest, list[PackageElement], list[PackageChunk]]:
        manifest = await self.get_package_manifest(package_id)
        files_map = {f.filename: f for f in manifest.files}
        elements: list[PackageElement] = []
        chunks: list[PackageChunk] = []

        for fname, cls, out_list in (
            ("elements.jsonl", PackageElement, elements),
            ("chunks.jsonl", PackageChunk, chunks),
        ):
            entry = files_map[fname]
            r = await self._client.get(entry.url)
            self._raise_for_error(r)
            raw = r.content
            if hashlib.sha256(raw).hexdigest() != entry.sha256:
                raise DocFlowClientError(500, f"SHA-256 verification failed for {fname}", code="INTEGRITY_ERROR")
            for line in raw.decode("utf-8").splitlines():
                if line.strip():
                    out_list.append(cls(**json.loads(line)))  # type: ignore[arg-type]
        return manifest, elements, chunks

    async def get_page_preview(self, source_id: UUID, page_number: int) -> bytes:
        r = await self._client.get(f"/v1/sources/{source_id}/pages/{page_number}/preview")
        self._raise_for_error(r)
        return r.content
