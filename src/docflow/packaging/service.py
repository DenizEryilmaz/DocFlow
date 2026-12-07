"""Decoupled RAG-ready document preparation & atomic versioned package publishing service.

Requires ZERO embedding models or vector databases. Supports:
- Source registration with UploadGuard (413/415/422) and Idempotency-Key (409 Conflict)
- Background/sync processing jobs with profile selection (fast | docling | adaptive)
- Staged package build (manifest.json, elements.jsonl, chunks.jsonl) -> verify -> atomic publish
- Delete race protection: deleted sources block in-flight package publication and revoke access
- Re-processing protection: failed jobs never overwrite the last published package
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import threading
from typing import Any
from uuid import UUID, uuid4

import fitz

from docflow.core.canonical import canonical_digest, sha256_bytes
from docflow.domain.models import EvidenceElement, Principal
from docflow.ingestion.store import ImmutableArtifactStore
from docflow.packaging.models import (
    PACKAGE_SCHEMA_VERSION,
    PackageChunk,
    PackageElement,
    PackageFileEntry,
    PackageManifest,
    PageRoutingRecord,
    ProcessingJobRecord,
    ProcessingProfile,
    SourceListResponse,
    SourceRecord,
)
from docflow.parsing.chunker import LayoutAwareChunker
from docflow.parsing.docling_adapter import AdaptiveDocumentParser, DoclingLayoutOCRAdapter
from docflow.parsing.pdf_backend import BaselineDocumentParser, PageProfile
from docflow.security.upload_guard import FileSecurityError, SecurityLimits, validate_upload_bytes


class PackageServiceError(Exception):
    """Structured error mapped directly to RFC 9457 application/problem+json."""

    def __init__(self, *, status: int, code: str, title: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail


def _classify_upload_rejection(exc: FileSecurityError) -> tuple[int, str, str]:
    code = exc.code
    if code in ("FILE_TOO_LARGE", "TOO_MANY_PAGES", "IMAGE_BOMB", "IMAGE_TOO_LARGE"):
        return 413, code, "Upload exceeds size, page, or pixel limit"
    if code in ("UNSUPPORTED_MAGIC_BYTES", "MIME_MISMATCH"):
        return 415, code, "Unsupported or invalid media type"
    return 422, code, "Document failed security or structure validation"


def _can_access_classification(principal: Principal, classification: str) -> bool:
    if "admin" in principal.roles:
        return True
    if classification == "restricted":
        return False
    if classification == "confidential":
        return "reviewer" in principal.roles or "publisher" in principal.roles
    return True


def _extract_printed_page_label(doc: fitz.Document, page_index: int) -> str | None:
    try:
        lbl = doc[page_index].get_label()
        if lbl and str(lbl).strip():
            return str(lbl).strip()
    except Exception:
        pass
    return None


class SourcePackageService:
    """Self-contained source, processing-job, and immutable package manager."""

    def __init__(
        self,
        *,
        storage_dir: Path,
        artifact_store: ImmutableArtifactStore | None = None,
        security_limits: SecurityLimits | None = None,
        native_parser: BaselineDocumentParser | None = None,
        docling_parser: DoclingLayoutOCRAdapter | None = None,
        chunker: LayoutAwareChunker | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.packages_dir = self.storage_dir / "packages"
        self.staging_dir = self.storage_dir / "staging"
        self.packages_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)

        self.artifact_store = artifact_store or ImmutableArtifactStore(self.storage_dir / "blobs")
        self.security_limits = security_limits or SecurityLimits()
        self.native_parser = native_parser or BaselineDocumentParser()
        self._docling_parser = docling_parser
        self.chunker = chunker or LayoutAwareChunker()

        self._lock = threading.RLock()
        self._sources: dict[UUID, SourceRecord] = {}
        self._jobs: dict[UUID, ProcessingJobRecord] = {}
        self._packages: dict[UUID, PackageManifest] = {}
        self._package_dirs: dict[UUID, Path] = {}
        # (tenant_id, route_key, idempotency_key) -> (request_fingerprint, resource_id)
        self._idempotency: dict[tuple[str, str, str], tuple[str, UUID]] = {}
        # Optional fault injection hook for testing crash/partial failure isolation
        self._fail_next_job_for_source: set[UUID] = set()

    def _get_docling_parser(self) -> DoclingLayoutOCRAdapter:
        if self._docling_parser is None:
            self._docling_parser = DoclingLayoutOCRAdapter(chunker=self.chunker)
        return self._docling_parser

    def _profile_config_hash(self, profile: ProcessingProfile) -> str:
        return canonical_digest(
            {
                "schema_version": PACKAGE_SCHEMA_VERSION,
                "profile": profile,
                "native_config": self.native_parser.config_hash,
                "chunker_config": self.chunker.config_hash,
            }
        )

    def register_source(
        self,
        *,
        principal: Principal,
        filename: str,
        content: bytes,
        declared_mime: str | None = None,
        classification: str = "internal",
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[SourceRecord, bool]:
        """Validate, store, and register a source document. Returns (record, created_new)."""
        if classification not in ("public", "internal", "confidential", "restricted"):
            raise PackageServiceError(
                status=422,
                code="INVALID_METADATA",
                title="Invalid classification",
                detail=f"Unsupported classification '{classification}'.",
            )
        meta = dict(metadata or {})
        try:
            validated = validate_upload_bytes(
                content,
                filename,
                declared_mime=declared_mime,
                limits=self.security_limits,
            )
        except FileSecurityError as exc:
            st, code, title = _classify_upload_rejection(exc)
            raise PackageServiceError(status=st, code=code, title=title, detail=str(exc)) from exc

        actual_sha = sha256_bytes(content)
        req_fp = canonical_digest(
            {
                "filename": validated.safe_filename,
                "sha256": actual_sha,
                "classification": classification,
                "metadata": meta,
            }
        )

        with self._lock:
            if idempotency_key:
                k = (principal.tenant_id, "POST:/v1/sources", idempotency_key)
                if k in self._idempotency:
                    prev_fp, prev_id = self._idempotency[k]
                    if prev_fp != req_fp:
                        raise PackageServiceError(
                            status=409,
                            code="IDEMPOTENCY_CONFLICT",
                            title="Idempotency key reused with different payload",
                            detail="Idempotency-Key was already used with a different source payload.",
                        )
                    existing = self._sources.get(prev_id)
                    if existing is not None and existing.deleted_at is None:
                        return existing, False

            source_id = uuid4()
            self.artifact_store.put_revision_source(principal.tenant_id, source_id, content, actual_sha)
            rec = SourceRecord(
                source_id=source_id,
                tenant_id=principal.tenant_id,
                filename=validated.safe_filename,
                mime_type=validated.mime_type,
                size_bytes=len(content),
                source_sha256=actual_sha,
                page_count=validated.page_count,
                classification=classification,  # type: ignore[arg-type]
                metadata=meta,
                created_by=principal.subject_id,
            )
            self._sources[rec.source_id] = rec
            if idempotency_key:
                self._idempotency[(principal.tenant_id, "POST:/v1/sources", idempotency_key)] = (
                    req_fp,
                    rec.source_id,
                )
            return rec, True

    def _require_source(self, principal: Principal, source_id: UUID) -> SourceRecord:
        src = self._sources.get(source_id)
        if src is None or src.deleted_at is not None or src.tenant_id != principal.tenant_id:
            raise PackageServiceError(
                status=404,
                code="SOURCE_NOT_FOUND",
                title="Source not found",
                detail=f"Source '{source_id}' does not exist or is no longer accessible.",
            )
        if not _can_access_classification(principal, src.classification):
            raise PackageServiceError(
                status=403,
                code="ACCESS_DENIED",
                title="Access denied",
                detail="Insufficient role for this source classification.",
            )
        return src

    def get_source(self, principal: Principal, source_id: UUID) -> SourceRecord:
        with self._lock:
            return self._require_source(principal, source_id)

    def list_sources(
        self,
        principal: Principal,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> SourceListResponse:
        with self._lock:
            visible = [
                s
                for s in self._sources.values()
                if s.tenant_id == principal.tenant_id
                and s.deleted_at is None
                and _can_access_classification(principal, s.classification)
            ]
            visible.sort(key=lambda s: (s.created_at, str(s.source_id)))
            total = len(visible)
            page = visible[offset : offset + limit]
            return SourceListResponse(
                items=page,
                total=total,
                limit=limit,
                offset=offset,
                has_more=(offset + len(page)) < total,
            )

    def create_processing_job(
        self,
        *,
        principal: Principal,
        source_id: UUID,
        profile: ProcessingProfile = "adaptive",
        force_reprocess: bool = False,
        idempotency_key: str | None = None,
    ) -> tuple[ProcessingJobRecord, bool]:
        with self._lock:
            src = self._require_source(principal, source_id)
            cfg_hash = self._profile_config_hash(profile)
            req_fp = canonical_digest(
                {
                    "source_id": str(source_id),
                    "source_sha256": src.source_sha256,
                    "profile": profile,
                    "force_reprocess": force_reprocess,
                }
            )
            if idempotency_key:
                k = (principal.tenant_id, f"POST:/v1/sources/{source_id}/processing-jobs", idempotency_key)
                if k in self._idempotency:
                    prev_fp, prev_id = self._idempotency[k]
                    if prev_fp != req_fp:
                        raise PackageServiceError(
                            status=409,
                            code="IDEMPOTENCY_CONFLICT",
                            title="Idempotency key conflict",
                            detail="Idempotency-Key was already used with different processing parameters.",
                        )
                    return self._jobs[prev_id], False

            # Prevent duplicate concurrent jobs for the same (source, sha256, config_hash)
            for existing in self._jobs.values():
                if (
                    existing.tenant_id == principal.tenant_id
                    and existing.source_id == source_id
                    and existing.source_sha256 == src.source_sha256
                    and existing.config_hash == cfg_hash
                ):
                    if existing.status in ("queued", "running"):
                        return existing, False
                    if existing.status == "succeeded" and not force_reprocess:
                        return existing, False

            job = ProcessingJobRecord(
                tenant_id=principal.tenant_id,
                source_id=source_id,
                source_sha256=src.source_sha256,
                profile=profile,
                config_hash=cfg_hash,
                status="queued",
                stage="queued",
                created_by=principal.subject_id,
            )
            self._jobs[job.job_id] = job
            if idempotency_key:
                self._idempotency[
                    (principal.tenant_id, f"POST:/v1/sources/{source_id}/processing-jobs", idempotency_key)
                ] = (req_fp, job.job_id)
            return job, True

    def execute_job(self, job_id: UUID) -> ProcessingJobRecord:
        """Run a queued processing job: parse -> stage -> verify -> atomic publish."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise PackageServiceError(
                    status=404, code="JOB_NOT_FOUND", title="Job not found", detail=f"Job '{job_id}' not found."
                )
            if job.status in ("succeeded", "cancelled"):
                return job
            src = self._sources.get(job.source_id)
            if src is None or src.deleted_at is not None:
                job = job.model_copy(
                    update={
                        "status": "cancelled",
                        "stage": "source_deleted",
                        "error_code": "SOURCE_DELETED",
                        "error_detail": "Source was deleted before job started.",
                        "updated_at": datetime.now(timezone.utc),
                    }
                )
                self._jobs[job_id] = job
                return job

            job = job.model_copy(
                update={
                    "status": "running",
                    "stage": "parsing",
                    "attempt": job.attempt + 1,
                    "updated_at": datetime.now(timezone.utc),
                }
            )
            self._jobs[job_id] = job

        # Perform parsing & staging outside the global lock
        stage_dir = self.staging_dir / str(job_id)
        try:
            if src.source_id in self._fail_next_job_for_source:
                self._fail_next_job_for_source.discard(src.source_id)
                raise RuntimeError("Injected transient processing failure")

            raw_bytes = self.artifact_store.read_revision_source(src.tenant_id, src.source_id, src.source_sha256)
            elements, routing, parser_name, parser_ver = self._parse_source(
                src=src,
                data=raw_bytes,
                profile=job.profile,
                run_id=job.job_id,
            )

            # Collect printed page labels & rotations for PDFs
            printed_labels: dict[int, str | None] = {}
            rotations: dict[int, int] = {}
            if src.mime_type == "application/pdf":
                with fitz.open(stream=raw_bytes, filetype="pdf") as pdf_doc:
                    for i in range(len(pdf_doc)):
                        printed_labels[i + 1] = _extract_printed_page_label(pdf_doc, i)
                        rotations[i + 1] = int(pdf_doc[i].rotation or 0)

            package_id = uuid4()
            pkg_elements: list[PackageElement] = []
            for order_idx, el in enumerate(elements):
                bbox_missing = None
                if el.bbox is None:
                    bbox_missing = "parser_no_bbox"
                pkg_elements.append(
                    PackageElement(
                        element_id=el.evidence_id,
                        source_id=src.source_id,
                        page_number=el.page_number,
                        printed_page_label=printed_labels.get(el.page_number),
                        reading_order=order_idx,
                        section_path=list(el.section_path),
                        element_type=el.element_type,
                        raw_text=el.raw_text,
                        normalized_text=el.normalized_text,
                        bbox=el.bbox,
                        rotation=rotations.get(el.page_number, 0),
                        bbox_missing_reason=bbox_missing,
                        table_cell=el.table_cell,
                        identifiers_exact=list(el.identifiers_exact),
                        quality_flags=list(el.quality_flags),
                    )
                )

            pkg_chunks = self._build_chunks(src.source_id, package_id, pkg_elements)

            # Quality status is explicitly separated from job status
            warn_counter: Counter[str] = Counter()
            needs_review_pages_set: set[int] = set()
            for pe in pkg_elements:
                for flag in pe.quality_flags:
                    warn_counter[flag] += 1
                    if flag in ("needs_review", "empty_extraction", "low_ocr_confidence", "broken_glyphs"):
                        needs_review_pages_set.add(pe.page_number)
            for rt in routing:
                for w in rt.warnings:
                    warn_counter[w] += 1
                    if w in ("needs_review", "low_text_density"):
                        needs_review_pages_set.add(rt.page_number)

            quality_status = "needs_review" if needs_review_pages_set else "ready"

            # Stage files to disk & verify integrity before atomic publish
            if stage_dir.exists():
                shutil.rmtree(stage_dir)
            stage_dir.mkdir(parents=True, exist_ok=True)

            el_bytes = "".join(
                json.dumps(pe.model_dump(mode="json"), ensure_ascii=False) + "\n" for pe in pkg_elements
            ).encode("utf-8")
            ch_bytes = "".join(
                json.dumps(pc.model_dump(mode="json"), ensure_ascii=False) + "\n" for pc in pkg_chunks
            ).encode("utf-8")

            # Verify referential integrity: every chunk element_id exists & every page_number in [1, page_count]
            valid_el_ids = {pe.element_id for pe in pkg_elements}
            for pe in pkg_elements:
                if not (1 <= pe.page_number <= src.page_count):
                    raise ValueError(f"Element page_number {pe.page_number} out of range 1..{src.page_count}")
            for pc in pkg_chunks:
                if not all(eid in valid_el_ids for eid in pc.element_ids):
                    raise ValueError(f"Chunk {pc.chunk_id} references unknown element_id")

            (stage_dir / "elements.jsonl").write_bytes(el_bytes)
            (stage_dir / "chunks.jsonl").write_bytes(ch_bytes)

            files = [
                PackageFileEntry(
                    filename="elements.jsonl",
                    media_type="application/x-ndjson",
                    size_bytes=len(el_bytes),
                    sha256=sha256_bytes(el_bytes),
                    url=f"/v1/packages/{package_id}/files/elements.jsonl",
                    record_count=len(pkg_elements),
                ),
                PackageFileEntry(
                    filename="chunks.jsonl",
                    media_type="application/x-ndjson",
                    size_bytes=len(ch_bytes),
                    sha256=sha256_bytes(ch_bytes),
                    url=f"/v1/packages/{package_id}/files/chunks.jsonl",
                    record_count=len(pkg_chunks),
                ),
            ]

            manifest = PackageManifest(
                schema_version=PACKAGE_SCHEMA_VERSION,
                package_id=package_id,
                source_id=src.source_id,
                tenant_id=src.tenant_id,
                processing_run_id=job.job_id,
                source_sha256=src.source_sha256,
                parser_name=parser_name,
                parser_version=parser_ver,
                config_hash=job.config_hash,
                profile=job.profile,
                page_count=src.page_count,
                quality_status=quality_status,  # type: ignore[arg-type]
                warnings_summary=dict(warn_counter),
                needs_review_pages=sorted(needs_review_pages_set),
                page_routing=routing,
                files=files,
                revision_metadata=src.metadata.get("revision_metadata"),
            )
            (stage_dir / "manifest.json").write_text(
                json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            # Atomic publish under lock, guarding against concurrent DELETE /v1/sources/{id}
            final_dir = self.packages_dir / str(package_id)
            with self._lock:
                cur_src = self._sources.get(src.source_id)
                if cur_src is None or cur_src.deleted_at is not None:
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    cancelled_job = job.model_copy(
                        update={
                            "status": "cancelled",
                            "stage": "source_deleted_before_publish",
                            "error_code": "SOURCE_DELETED",
                            "error_detail": "Source was deleted before package publish; package discarded.",
                            "updated_at": datetime.now(timezone.utc),
                        }
                    )
                    self._jobs[job_id] = cancelled_job
                    return cancelled_job

                os.replace(stage_dir, final_dir)
                self._packages[package_id] = manifest
                self._package_dirs[package_id] = final_dir
                self._sources[src.source_id] = cur_src.model_copy(
                    update={
                        "latest_package_id": package_id,
                        "latest_package_url": f"/v1/packages/{package_id}",
                    }
                )
                done_job = job.model_copy(
                    update={
                        "status": "succeeded",
                        "stage": "published",
                        "package_id": package_id,
                        "package_url": f"/v1/packages/{package_id}",
                        "error_code": None,
                        "error_detail": None,
                        "updated_at": datetime.now(timezone.utc),
                    }
                )
                self._jobs[job_id] = done_job
                return done_job

        except Exception as exc:
            shutil.rmtree(stage_dir, ignore_errors=True)
            with self._lock:
                failed_job = job.model_copy(
                    update={
                        "status": "failed",
                        "stage": "failed",
                        "error_code": type(exc).__name__.upper(),
                        "error_detail": str(exc)[:300],
                        "updated_at": datetime.now(timezone.utc),
                    }
                )
                self._jobs[job_id] = failed_job
                return failed_job

    def _parse_source(
        self,
        *,
        src: SourceRecord,
        data: bytes,
        profile: ProcessingProfile,
        run_id: UUID,
    ) -> tuple[list[EvidenceElement], list[PageRoutingRecord], str, str]:
        fam_id = src.source_id
        rev_id = src.source_id
        if profile == "fast":
            els, profiles = self.native_parser.parse_document(
                data=data,
                mime_type=src.mime_type,
                tenant_id=src.tenant_id,
                family_id=fam_id,
                revision_id=rev_id,
                ingestion_run_id=run_id,
            )
            routing = [
                PageRoutingRecord(
                    page_number=p.page_number,
                    chosen_tier="native_fast",
                    reason="profile_fast",
                    char_count=p.char_count,
                    needs_ocr=p.needs_ocr,
                    warnings=["low_text_density"] if p.needs_ocr else [],
                )
                for p in profiles
            ]
            return els, routing, "pymupdf-baseline", "1.26.7"

        if profile == "docling":
            dl = self._get_docling_parser()
            els = dl.parse_document(
                data=data,
                mime_type=src.mime_type,
                tenant_id=src.tenant_id,
                family_id=fam_id,
                revision_id=rev_id,
                ingestion_run_id=run_id,
            )
            routing = [
                PageRoutingRecord(
                    page_number=p_no,
                    chosen_tier="docling_layout_ocr",
                    reason="profile_docling",
                    char_count=sum(len(e.raw_text) for e in els if e.page_number == p_no),
                    needs_ocr=True,
                )
                for p_no in range(1, src.page_count + 1)
            ]
            return els, routing, dl.parser_name, dl._docling_version

        # profile == "adaptive"
        adaptive = AdaptiveDocumentParser(
            native_parser=self.native_parser,
            heavy_parser=self._get_docling_parser(),
            chunker=self.chunker,
        )
        els, profiles, decisions = adaptive.parse_document(
            data=data,
            mime_type=src.mime_type,
            tenant_id=src.tenant_id,
            family_id=fam_id,
            revision_id=rev_id,
            ingestion_run_id=run_id,
        )
        prof_by_page: dict[int, PageProfile] = {p.page_number: p for p in profiles}
        routing = []
        for d in decisions:
            p = prof_by_page.get(d.page_number)
            routing.append(
                PageRoutingRecord(
                    page_number=d.page_number,
                    chosen_tier=d.chosen_tier,
                    reason=d.reason,
                    char_count=p.char_count if p else 0,
                    needs_ocr=p.needs_ocr if p else False,
                )
            )
        return els, routing, "docflow-adaptive", "1.0"

    def _build_chunks(
        self,
        source_id: UUID,
        package_id: UUID,
        elements: list[PackageElement],
    ) -> list[PackageChunk]:
        chunks: list[PackageChunk] = []
        order = 0
        for pe in elements:
            txt = pe.raw_text.strip()
            if not txt:
                continue
            chunk_id = f"chk_{order:05d}_{str(pe.element_id)[:8]}"
            chunks.append(
                PackageChunk(
                    chunk_id=chunk_id,
                    source_id=source_id,
                    package_id=package_id,
                    chunk_order=order,
                    page_numbers=[pe.page_number],
                    section_path=list(pe.section_path),
                    element_ids=[pe.element_id],
                    text=txt,
                    quality_flags=list(pe.quality_flags),
                )
            )
            order += 1
        return chunks

    def get_job(self, principal: Principal, job_id: UUID) -> ProcessingJobRecord:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.tenant_id != principal.tenant_id:
                raise PackageServiceError(
                    status=404, code="JOB_NOT_FOUND", title="Job not found", detail=f"Job '{job_id}' not found."
                )
            # Check source access if source still exists
            src = self._sources.get(job.source_id)
            if src is not None and not _can_access_classification(principal, src.classification):
                raise PackageServiceError(
                    status=403, code="ACCESS_DENIED", title="Access denied", detail="Forbidden."
                )
            return job

    def get_package(self, principal: Principal, package_id: UUID) -> PackageManifest:
        with self._lock:
            manifest = self._packages.get(package_id)
            if manifest is None or manifest.tenant_id != principal.tenant_id:
                raise PackageServiceError(
                    status=404,
                    code="PACKAGE_NOT_FOUND",
                    title="Package not found",
                    detail=f"Package '{package_id}' not found.",
                )
            # Verify source is not deleted and caller has permission
            self._require_source(principal, manifest.source_id)
            return manifest

    def get_package_file_bytes(
        self,
        principal: Principal,
        package_id: UUID,
        filename: str,
    ) -> tuple[bytes, str]:
        if filename not in ("elements.jsonl", "chunks.jsonl", "manifest.json"):
            raise PackageServiceError(
                status=404,
                code="PACKAGE_FILE_NOT_FOUND",
                title="Package file not found",
                detail=f"File '{filename}' is not exposed by package '{package_id}'.",
            )
        with self._lock:
            self.get_package(principal, package_id)
            pkg_dir = self._package_dirs.get(package_id)
            if pkg_dir is None or not (pkg_dir / filename).is_file():
                raise PackageServiceError(
                    status=404,
                    code="PACKAGE_FILE_NOT_FOUND",
                    title="Package file not found",
                    detail=f"File '{filename}' missing.",
                )
            media_type = "application/json" if filename.endswith(".json") else "application/x-ndjson"
            return (pkg_dir / filename).read_bytes(), media_type

    def render_page_preview(self, principal: Principal, source_id: UUID, page_number: int) -> bytes:
        src = self.get_source(principal, source_id)
        if page_number < 1 or page_number > src.page_count:
            raise PackageServiceError(
                status=404,
                code="PAGE_OUT_OF_RANGE",
                title="Page number out of range",
                detail=f"Physical page_number must be between 1 and {src.page_count}.",
            )
        raw = self.artifact_store.read_revision_source(src.tenant_id, src.source_id, src.source_sha256)
        if src.mime_type == "application/pdf":
            with fitz.open(stream=raw, filetype="pdf") as doc:
                pix = doc[page_number - 1].get_pixmap(dpi=130)
                return bytes(pix.tobytes("png"))
        return raw

    def delete_source(self, principal: Principal, source_id: UUID) -> None:
        with self._lock:
            src = self._require_source(principal, source_id)
            now = datetime.now(timezone.utc)
            self._sources[source_id] = src.model_copy(
                update={
                    "deleted_at": now,
                    "latest_package_id": None,
                    "latest_package_url": None,
                }
            )
            # Revoke/remove all published packages belonging to this source
            to_remove = [pid for pid, m in self._packages.items() if m.source_id == source_id]
            for pid in to_remove:
                self._packages.pop(pid, None)
                pkg_dir = self._package_dirs.pop(pid, None)
                if pkg_dir is not None:
                    shutil.rmtree(pkg_dir, ignore_errors=True)
            # Cancel any still-queued jobs for this source
            for jid, j in list(self._jobs.items()):
                if j.source_id == source_id and j.status == "queued":
                    self._jobs[jid] = j.model_copy(
                        update={
                            "status": "cancelled",
                            "stage": "source_deleted",
                            "error_code": "SOURCE_DELETED",
                            "updated_at": now,
                        }
                    )
