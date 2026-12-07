"""Ingestion job state machine, lease/heartbeat semantics, and idempotent job records."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from pydantic import Field

from docflow.domain.models import JobStatus, StrictModel

TERMINAL_JOB_STATES: frozenset[JobStatus] = frozenset({"PUBLISHED", "FAILED", "CANCELLED"})
ACTIVE_LEASE_STATES: frozenset[JobStatus] = frozenset(
    {"CLAIMED", "PREFLIGHT", "PARSING", "EMBEDDING", "STAGING"}
)

ALLOWED_JOB_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    "PENDING": frozenset({"CLAIMED", "CANCELLED", "FAILED"}),
    "CLAIMED": frozenset({"PREFLIGHT", "PENDING", "FAILED", "CANCELLED"}),
    "PREFLIGHT": frozenset({"PARSING", "PENDING", "FAILED", "CANCELLED"}),
    "PARSING": frozenset({"EMBEDDING", "PENDING", "FAILED", "CANCELLED"}),
    "EMBEDDING": frozenset({"STAGING", "PENDING", "FAILED", "CANCELLED"}),
    "STAGING": frozenset({"PUBLISHED", "PENDING", "FAILED", "CANCELLED"}),
    "PUBLISHED": frozenset(),
    "FAILED": frozenset(),
    "CANCELLED": frozenset(),
}


class IllegalJobTransitionError(ValueError):
    """Raised on an invalid ingestion job state transition."""


def validate_job_transition(current: JobStatus, target: JobStatus) -> JobStatus:
    if target not in ALLOWED_JOB_TRANSITIONS[current]:
        raise IllegalJobTransitionError(f"Geçersiz iş durumu geçişi: {current} -> {target}")
    return target


class IngestionJob(StrictModel):
    job_id: UUID = Field(default_factory=uuid4)
    tenant_id: str = Field(min_length=1, max_length=64)
    revision_id: UUID
    status: JobStatus = "PENDING"
    stage: str = "QUEUED"
    worker_id: str | None = None
    lease_until: datetime | None = None
    heartbeat_at: datetime | None = None
    attempts: int = Field(default=0, ge=0)
    max_attempts: int = Field(default=3, ge=1, le=10)
    error_code: str = ""
    error_detail: str = ""
    published_snapshot_id: UUID | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def is_lease_expired(self, now: datetime | None = None) -> bool:
        ref = now or datetime.now(timezone.utc)
        return (
            self.status in ACTIVE_LEASE_STATES
            and self.lease_until is not None
            and self.lease_until <= ref
        )

    def next_lease_deadline(self, lease_seconds: int = 60, now: datetime | None = None) -> datetime:
        ref = now or datetime.now(timezone.utc)
        return ref + timedelta(seconds=lease_seconds)
