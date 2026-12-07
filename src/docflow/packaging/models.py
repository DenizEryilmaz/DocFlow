"""Strict Pydantic v2 schemas for DocFlow's RAG-ready versioned document packages and REST API."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from docflow.domain.models import BoundingBox, ElementType, TableCellData

PACKAGE_SCHEMA_VERSION = "docflow.package.v1"

ProcessingProfile = Literal["fast", "docling", "adaptive"]
ProcessingJobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
PackageQualityStatus = Literal["ready", "needs_review"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ProblemDetail(_Strict):
    """RFC 9457 / 7807 application/problem+json error envelope."""

    type: str
    title: str
    status: int
    code: str
    detail: str
    instance: str | None = None


class SourceRecord(_Strict):
    source_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=255)
    mime_type: Literal["application/pdf", "image/png", "image/jpeg"]
    size_bytes: int = Field(ge=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int = Field(ge=1)
    classification: Literal["public", "internal", "confidential", "restricted"] = "internal"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_by: str = Field(min_length=1, max_length=128)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    deleted_at: datetime | None = None
    latest_package_id: UUID | None = None
    latest_package_url: str | None = None


class SourceListResponse(_Strict):
    items: list[SourceRecord]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool


class ProcessingJobRecord(_Strict):
    job_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    source_id: UUID
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    profile: ProcessingProfile = "adaptive"
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: ProcessingJobStatus = "queued"
    stage: str = "queued"
    attempt: int = Field(default=0, ge=0)
    error_code: str | None = None
    error_detail: str | None = None
    package_id: UUID | None = None
    package_url: str | None = None
    created_by: str = Field(min_length=1, max_length=128)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PageRoutingRecord(_Strict):
    page_number: int = Field(ge=1)
    chosen_tier: str
    reason: str
    char_count: int = Field(ge=0)
    needs_ocr: bool = False
    warnings: list[str] = Field(default_factory=list)


class PackageElement(_Strict):
    element_id: UUID
    source_id: UUID
    page_number: int = Field(ge=1)  # 1-based physical page
    printed_page_label: str | None = None
    reading_order: int = Field(ge=0)
    section_path: list[str] = Field(default_factory=list)
    element_type: ElementType
    raw_text: str
    normalized_text: str
    bbox: BoundingBox | None = None
    rotation: int = 0
    bbox_missing_reason: str | None = None
    table_cell: TableCellData | None = None
    identifiers_exact: list[str] = Field(default_factory=list)
    quality_flags: list[str] = Field(default_factory=list)


class PackageChunk(_Strict):
    chunk_id: str = Field(min_length=1, max_length=128)
    source_id: UUID
    package_id: UUID
    chunk_order: int = Field(ge=0)
    page_numbers: list[int] = Field(min_length=1)
    section_path: list[str] = Field(default_factory=list)
    element_ids: list[UUID] = Field(min_length=1)
    text: str = Field(min_length=1)
    quality_flags: list[str] = Field(default_factory=list)


class PackageFileEntry(_Strict):
    filename: str
    media_type: str
    size_bytes: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    url: str
    record_count: int = Field(ge=0)


class PackageManifest(_Strict):
    schema_version: str = PACKAGE_SCHEMA_VERSION
    package_id: UUID = Field(default_factory=uuid4)
    source_id: UUID
    tenant_id: str = Field(min_length=1, max_length=64)
    processing_run_id: UUID
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parser_name: str
    parser_version: str
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    profile: ProcessingProfile
    page_count: int = Field(ge=1)
    quality_status: PackageQualityStatus
    warnings_summary: dict[str, int] = Field(default_factory=dict)
    needs_review_pages: list[int] = Field(default_factory=list)
    page_routing: list[PageRoutingRecord] = Field(default_factory=list)
    files: list[PackageFileEntry] = Field(default_factory=list)
    revision_metadata: dict[str, Any] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
