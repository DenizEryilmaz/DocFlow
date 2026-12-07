"""Transactional catalog, job queue, staged ingestion, atomic snapshot publishing, and hard purge."""
from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol
from uuid import UUID, uuid4

from docflow.core.canonical import canonical_digest
from docflow.domain.models import (
    DocumentFamily,
    DocumentRevision,
    EvidenceElement,
    IndexSnapshot,
    JobStatus,
    RevisionStatusEvent,
)
from docflow.ingestion.jobs import (
    ACTIVE_LEASE_STATES,
    IngestionJob,
    validate_job_transition,
)


class IdempotencyConflictError(ValueError):
    """Raised when the same Idempotency-Key is reused with a different request payload."""


class ResourceNotFoundError(LookupError):
    """Raised when a requested entity does not exist."""


class MixedSnapshotModelError(ValueError):
    """Raised when attempting to publish a snapshot mixing incompatible embedding or sparse analyzer models."""


@dataclass
class StagedIngestionRun:
    ingestion_run_id: UUID
    tenant_id: str
    revision_id: UUID
    parser_profile: str
    config_hash: str
    element_count: int
    manifest_digest: str
    status: str = "STAGING"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


class CatalogRepository(Protocol):
    async def run_idempotent(
        self,
        tenant_id: str,
        actor_id: str,
        idem_key: str,
        request_payload: Any,
        operation: Callable[[], Any],
    ) -> dict[str, Any]: ...

    async def create_family(self, family: DocumentFamily) -> DocumentFamily: ...
    async def get_family(self, family_id: UUID) -> DocumentFamily | None: ...
    async def list_families(self, tenant_id: str) -> list[DocumentFamily]: ...

    async def create_revision(
        self,
        revision: DocumentRevision,
        initial_events: list[RevisionStatusEvent],
    ) -> DocumentRevision: ...
    async def get_revision(self, revision_id: UUID) -> DocumentRevision | None: ...
    async def list_revisions(self, tenant_id: str, family_id: UUID | None = None) -> list[DocumentRevision]: ...
    async def append_status_event(self, event: RevisionStatusEvent) -> None: ...
    async def get_status_events(self, revision_ids: list[UUID]) -> dict[UUID, list[RevisionStatusEvent]]: ...

    async def enqueue_job(self, job: IngestionJob) -> IngestionJob: ...
    async def get_job(self, job_id: UUID) -> IngestionJob | None: ...
    async def claim_next_job(
        self,
        worker_id: str,
        *,
        lease_seconds: int = 60,
        now: datetime | None = None,
    ) -> IngestionJob | None: ...
    async def heartbeat_job(
        self,
        job_id: UUID,
        worker_id: str,
        *,
        stage: str | None = None,
        status: JobStatus | None = None,
        lease_seconds: int = 60,
        now: datetime | None = None,
    ) -> IngestionJob: ...
    async def fail_or_requeue_job(
        self,
        job_id: UUID,
        worker_id: str,
        error_code: str,
        error_detail: str,
        *,
        retryable: bool = True,
        now: datetime | None = None,
    ) -> IngestionJob: ...
    async def recover_expired_leases(self, *, now: datetime | None = None) -> list[IngestionJob]: ...

    async def stage_ingestion_run(
        self,
        run: StagedIngestionRun,
        elements: list[EvidenceElement],
    ) -> StagedIngestionRun: ...
    async def publish_revision_run(
        self,
        *,
        tenant_id: str,
        revision_id: UUID,
        ingestion_run_id: UUID,
        job_id: UUID | None,
        embedding_model_id: str,
        embedding_model_revision: str,
        sparse_analyzer_version: str,
        chunker_config_hash: str,
    ) -> IndexSnapshot: ...

    async def get_active_snapshot(self, tenant_id: str) -> IndexSnapshot | None: ...
    async def get_snapshot(self, snapshot_id: UUID) -> IndexSnapshot | None: ...
    async def get_evidence(self, evidence_id: UUID) -> EvidenceElement | None: ...
    async def list_evidence_for_runs(
        self,
        tenant_id: str,
        ingestion_run_ids: list[UUID],
    ) -> list[EvidenceElement]: ...

    async def purge_revision(self, tenant_id: str, revision_id: UUID) -> tuple[list[UUID], IndexSnapshot | None]:
        """Hard-delete a revision and its evidence/runs; returns (purged_run_ids, updated_active_snapshot)."""
        ...

    async def purge_family(
        self,
        tenant_id: str,
        family_id: UUID,
    ) -> tuple[list[UUID], list[UUID], IndexSnapshot | None]:
        """Hard-delete a family, all its revisions/runs/elements, and update active snapshot."""
        ...


class InMemoryCatalogRepository:
    """Thread/coroutine-safe transactional repository for CPU quickstart and unit/security tests."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._families: dict[UUID, DocumentFamily] = {}
        self._revisions: dict[UUID, DocumentRevision] = {}
        self._events: dict[UUID, list[RevisionStatusEvent]] = {}
        self._jobs: dict[UUID, IngestionJob] = {}
        self._runs: dict[UUID, StagedIngestionRun] = {}
        self._elements: dict[UUID, EvidenceElement] = {}
        self._run_elements: dict[UUID, list[UUID]] = {}
        self._snapshots: dict[UUID, IndexSnapshot] = {}
        self._active_snapshots: dict[str, UUID] = {}
        self._idempotency: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
        self._idem_locks: dict[tuple[str, str, str], asyncio.Lock] = {}

    async def run_idempotent(
        self,
        tenant_id: str,
        actor_id: str,
        idem_key: str,
        request_payload: Any,
        operation: Callable[[], Any],
    ) -> dict[str, Any]:
        digest = canonical_digest(request_payload)
        scope_key = (tenant_id, actor_id, idem_key)
        async with self._lock:
            key_lock = self._idem_locks.setdefault(scope_key, asyncio.Lock())

        async with key_lock:
            async with self._lock:
                existing = self._idempotency.get(scope_key)
                if existing is not None:
                    saved_digest, saved_resp = existing
                    if saved_digest != digest:
                        raise IdempotencyConflictError(
                            "Aynı Idempotency-Key farklı istek içeriğiyle yeniden kullanılamaz."
                        )
                    return deepcopy(saved_resp)

            result = await operation()
            async with self._lock:
                self._idempotency[scope_key] = (digest, deepcopy(result))
            return deepcopy(result)

    async def create_family(self, family: DocumentFamily) -> DocumentFamily:
        async with self._lock:
            for fam in self._families.values():
                if fam.tenant_id == family.tenant_id and fam.code == family.code:
                    raise ValueError(f"Bu kiracıda '{family.code}' kodlu belge ailesi zaten mevcut.")
            self._families[family.family_id] = family.model_copy(deep=True)
            return family.model_copy(deep=True)

    async def get_family(self, family_id: UUID) -> DocumentFamily | None:
        async with self._lock:
            f = self._families.get(family_id)
            return f.model_copy(deep=True) if f else None

    async def list_families(self, tenant_id: str) -> list[DocumentFamily]:
        async with self._lock:
            return [
                f.model_copy(deep=True)
                for f in self._families.values()
                if f.tenant_id == tenant_id
            ]

    async def create_revision(
        self,
        revision: DocumentRevision,
        initial_events: list[RevisionStatusEvent],
    ) -> DocumentRevision:
        async with self._lock:
            fam = self._families.get(revision.family_id)
            if fam is None or fam.tenant_id != revision.tenant_id:
                raise ResourceNotFoundError("Belge ailesi bulunamadı veya kiracı uyuşmuyor.")
            for rev in self._revisions.values():
                if rev.family_id == revision.family_id and rev.revision_label == revision.revision_label:
                    raise ValueError(f"'{revision.revision_label}' revizyon etiketi bu ailede zaten kayıtlı.")
            if revision.supersedes_revision_id is not None:
                target = self._revisions.get(revision.supersedes_revision_id)
                if target is None or target.family_id != revision.family_id:
                    raise ValueError("Supersede edilen revizyon aynı belge ailesinde bulunmalıdır.")
            self._revisions[revision.revision_id] = revision.model_copy(deep=True)
            self._events[revision.revision_id] = [ev.model_copy(deep=True) for ev in initial_events]
            return revision.model_copy(deep=True)

    async def get_revision(self, revision_id: UUID) -> DocumentRevision | None:
        async with self._lock:
            r = self._revisions.get(revision_id)
            return r.model_copy(deep=True) if r else None

    async def list_revisions(self, tenant_id: str, family_id: UUID | None = None) -> list[DocumentRevision]:
        async with self._lock:
            out = [
                r.model_copy(deep=True)
                for r in self._revisions.values()
                if r.tenant_id == tenant_id and (family_id is None or r.family_id == family_id)
            ]
            return sorted(out, key=lambda r: r.uploaded_at)

    async def append_status_event(self, event: RevisionStatusEvent) -> None:
        async with self._lock:
            rev = self._revisions.get(event.revision_id)
            if rev is None:
                raise ResourceNotFoundError("Revizyon bulunamadı.")
            self._events.setdefault(event.revision_id, []).append(event.model_copy(deep=True))
            updated = rev.model_copy(
                update={
                    "status": event.status,
                    "retroactive_withdrawn": rev.retroactive_withdrawn
                    or (event.status == "withdrawn" and event.retroactive_invalidate),
                }
            )
            self._revisions[event.revision_id] = updated

    async def get_status_events(self, revision_ids: list[UUID]) -> dict[UUID, list[RevisionStatusEvent]]:
        async with self._lock:
            return {
                rid: [e.model_copy(deep=True) for e in self._events.get(rid, [])]
                for rid in revision_ids
            }

    async def enqueue_job(self, job: IngestionJob) -> IngestionJob:
        async with self._lock:
            rev = self._revisions.get(job.revision_id)
            if rev is None or rev.tenant_id != job.tenant_id:
                raise ResourceNotFoundError("İndekslenecek revizyon bulunamadı.")
            # Return existing active/pending job for the same revision if already queued/running
            for existing in self._jobs.values():
                if (
                    existing.tenant_id == job.tenant_id
                    and existing.revision_id == job.revision_id
                    and existing.status in ({"PENDING"} | ACTIVE_LEASE_STATES)
                ):
                    return existing.model_copy(deep=True)
            self._jobs[job.job_id] = job.model_copy(deep=True)
            return job.model_copy(deep=True)

    async def get_job(self, job_id: UUID) -> IngestionJob | None:
        async with self._lock:
            j = self._jobs.get(job_id)
            return j.model_copy(deep=True) if j else None

    async def recover_expired_leases(self, *, now: datetime | None = None) -> list[IngestionJob]:
        ref = now or datetime.now(timezone.utc)
        recovered: list[IngestionJob] = []
        async with self._lock:
            for jid, job in list(self._jobs.items()):
                if job.is_lease_expired(ref):
                    if job.attempts >= job.max_attempts:
                        next_status: JobStatus = validate_job_transition(job.status, "FAILED")
                        updated = job.model_copy(
                            update={
                                "status": next_status,
                                "stage": "LEASE_EXHAUSTED",
                                "worker_id": None,
                                "lease_until": None,
                                "error_code": "LEASE_EXPIRED_MAX_ATTEMPTS",
                                "error_detail": "İşçi kira süresi doldu ve maksimum deneme sayısına ulaşıldı.",
                                "updated_at": ref,
                            }
                        )
                    else:
                        next_status = validate_job_transition(job.status, "PENDING")
                        updated = job.model_copy(
                            update={
                                "status": next_status,
                                "stage": "REQUEUED_AFTER_LEASE_EXPIRY",
                                "worker_id": None,
                                "lease_until": None,
                                "error_code": "LEASE_EXPIRED",
                                "error_detail": "İşçi kira süresi doldu, yeniden kuyruğa alındı.",
                                "updated_at": ref,
                            }
                        )
                    self._jobs[jid] = updated
                    recovered.append(updated.model_copy(deep=True))
        return recovered

    async def claim_next_job(
        self,
        worker_id: str,
        *,
        lease_seconds: int = 60,
        now: datetime | None = None,
    ) -> IngestionJob | None:
        ref = now or datetime.now(timezone.utc)
        await self.recover_expired_leases(now=ref)
        async with self._lock:
            pending = [j for j in self._jobs.values() if j.status == "PENDING"]
            if not pending:
                return None
            pending.sort(key=lambda j: j.created_at)
            chosen = pending[0]
            validate_job_transition(chosen.status, "CLAIMED")
            claimed = chosen.model_copy(
                update={
                    "status": "CLAIMED",
                    "stage": "CLAIMED",
                    "worker_id": worker_id,
                    "attempts": chosen.attempts + 1,
                    "heartbeat_at": ref,
                    "lease_until": chosen.next_lease_deadline(lease_seconds, ref),
                    "updated_at": ref,
                }
            )
            self._jobs[chosen.job_id] = claimed
            return claimed.model_copy(deep=True)

    async def heartbeat_job(
        self,
        job_id: UUID,
        worker_id: str,
        *,
        stage: str | None = None,
        status: JobStatus | None = None,
        lease_seconds: int = 60,
        now: datetime | None = None,
    ) -> IngestionJob:
        ref = now or datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ResourceNotFoundError("İş bulunamadı.")
            if job.worker_id != worker_id or job.status not in ACTIVE_LEASE_STATES:
                raise PermissionError("İş kirası bu işçiye ait değil veya artık aktif değil.")
            if job.lease_until is not None and job.lease_until <= ref:
                raise PermissionError("İş kira süresi dolmuş.")
            new_status = validate_job_transition(job.status, status) if status and status != job.status else job.status
            updated = job.model_copy(
                update={
                    "status": new_status,
                    "stage": stage or job.stage,
                    "heartbeat_at": ref,
                    "lease_until": job.next_lease_deadline(lease_seconds, ref),
                    "updated_at": ref,
                }
            )
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def fail_or_requeue_job(
        self,
        job_id: UUID,
        worker_id: str,
        error_code: str,
        error_detail: str,
        *,
        retryable: bool = True,
        now: datetime | None = None,
    ) -> IngestionJob:
        ref = now or datetime.now(timezone.utc)
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ResourceNotFoundError("İş bulunamadı.")
            if job.worker_id != worker_id:
                raise PermissionError("İş kirası bu işçiye ait değil.")
            can_retry = retryable and job.attempts < job.max_attempts
            target: JobStatus = "PENDING" if can_retry else "FAILED"
            validate_job_transition(job.status, target)
            updated = job.model_copy(
                update={
                    "status": target,
                    "stage": "RETRY_QUEUED" if can_retry else "FAILED",
                    "worker_id": None,
                    "lease_until": None,
                    "error_code": error_code,
                    "error_detail": error_detail,
                    "updated_at": ref,
                }
            )
            self._jobs[job_id] = updated
            return updated.model_copy(deep=True)

    async def stage_ingestion_run(
        self,
        run: StagedIngestionRun,
        elements: list[EvidenceElement],
    ) -> StagedIngestionRun:
        """Persist staged evidence elements without mutating the active published snapshot."""
        expected_digest = canonical_digest([el.source_hash for el in elements])
        if run.manifest_digest != expected_digest or run.element_count != len(elements):
            raise ValueError("Staged run manifest özeti veya eleman sayısı doğrulanamadı.")
        async with self._lock:
            rev = self._revisions.get(run.revision_id)
            if rev is None or rev.tenant_id != run.tenant_id:
                raise ResourceNotFoundError("Staged run için revizyon bulunamadı.")
            self._runs[run.ingestion_run_id] = deepcopy(run)
            eids: list[UUID] = []
            for el in elements:
                if el.ingestion_run_id != run.ingestion_run_id or el.tenant_id != run.tenant_id:
                    raise ValueError("Kanıt elemanı kiracı veya run kimliği uyuşmuyor.")
                self._elements[el.evidence_id] = el.model_copy(deep=True)
                eids.append(el.evidence_id)
            self._run_elements[run.ingestion_run_id] = eids
            return deepcopy(run)

    async def publish_revision_run(
        self,
        *,
        tenant_id: str,
        revision_id: UUID,
        ingestion_run_id: UUID,
        job_id: UUID | None,
        embedding_model_id: str,
        embedding_model_revision: str,
        sparse_analyzer_version: str,
        chunker_config_hash: str,
    ) -> IndexSnapshot:
        """Atomically validate staged run and advance tenant's active snapshot pointer."""
        now = datetime.now(timezone.utc)
        async with self._lock:
            run = self._runs.get(ingestion_run_id)
            if run is None or run.tenant_id != tenant_id or run.revision_id != revision_id:
                raise ResourceNotFoundError("Yayınlanacak staged ingestion run bulunamadı.")
            stored_ids = self._run_elements.get(ingestion_run_id, [])
            stored_hashes = [self._elements[eid].source_hash for eid in stored_ids]
            if len(stored_ids) != run.element_count or canonical_digest(stored_hashes) != run.manifest_digest:
                raise ValueError("Snapshot yayınlama doğrulaması başarısız: eksik veya bozuk kanıt elemanı.")

            parent_id = self._active_snapshots.get(tenant_id)
            parent_snap = self._snapshots.get(parent_id) if parent_id else None
            if parent_snap is not None:
                other_revs = set(parent_snap.revision_run_map.keys()) - {str(revision_id)}
                if other_revs and (
                    parent_snap.embedding_model_id != embedding_model_id
                    or parent_snap.sparse_analyzer_version != sparse_analyzer_version
                ):
                    raise MixedSnapshotModelError(
                        "Aktif snapshot farklı bir embedding veya sparse analizör modeliyle oluşturulmuş; "
                        "karışık (mixed) snapshot yayınlanamaz."
                    )
            next_map: dict[str, str] = dict(parent_snap.revision_run_map) if parent_snap else {}
            next_map[str(revision_id)] = str(ingestion_run_id)

            manifest_digest = canonical_digest(
                {
                    "tenant_id": tenant_id,
                    "revision_run_map": next_map,
                    "embedding_model_id": embedding_model_id,
                    "embedding_model_revision": embedding_model_revision,
                    "sparse_analyzer_version": sparse_analyzer_version,
                    "chunker_config_hash": chunker_config_hash,
                }
            )

            snap = IndexSnapshot(
                snapshot_id=uuid4(),
                tenant_id=tenant_id,
                parent_snapshot_id=parent_id,
                revision_run_map=next_map,
                manifest_digest=manifest_digest,
                embedding_model_id=embedding_model_id,
                embedding_model_revision=embedding_model_revision,
                sparse_analyzer_version=sparse_analyzer_version,
                chunker_config_hash=chunker_config_hash,
                status="published",
                created_at=now,
                published_at=now,
            )

            if job_id is not None:
                job = self._jobs.get(job_id)
                if job is None:
                    raise ResourceNotFoundError("İlgili indeksleme işi bulunamadı.")
                validate_job_transition(job.status, "PUBLISHED")
                self._jobs[job_id] = job.model_copy(
                    update={
                        "status": "PUBLISHED",
                        "stage": "PUBLISHED",
                        "worker_id": None,
                        "lease_until": None,
                        "published_snapshot_id": snap.snapshot_id,
                        "updated_at": now,
                    }
                )

            run.status = "PUBLISHED"
            if parent_snap is not None:
                self._snapshots[parent_snap.snapshot_id] = parent_snap.model_copy(update={"status": "archived"})
            self._snapshots[snap.snapshot_id] = snap
            self._active_snapshots[tenant_id] = snap.snapshot_id
            return snap.model_copy(deep=True)

    async def get_active_snapshot(self, tenant_id: str) -> IndexSnapshot | None:
        async with self._lock:
            sid = self._active_snapshots.get(tenant_id)
            if sid is None:
                return None
            snap = self._snapshots.get(sid)
            return snap.model_copy(deep=True) if snap else None

    async def get_snapshot(self, snapshot_id: UUID) -> IndexSnapshot | None:
        async with self._lock:
            snap = self._snapshots.get(snapshot_id)
            return snap.model_copy(deep=True) if snap else None

    async def get_evidence(self, evidence_id: UUID) -> EvidenceElement | None:
        async with self._lock:
            el = self._elements.get(evidence_id)
            return el.model_copy(deep=True) if el else None

    async def list_evidence_for_runs(
        self,
        tenant_id: str,
        ingestion_run_ids: list[UUID],
    ) -> list[EvidenceElement]:
        allowed = set(ingestion_run_ids)
        if not allowed:
            return []
        async with self._lock:
            out: list[EvidenceElement] = []
            for rid in allowed:
                for eid in self._run_elements.get(rid, []):
                    el = self._elements.get(eid)
                    if el and el.tenant_id == tenant_id:
                        out.append(el.model_copy(deep=True))
            return out

    async def purge_revision(self, tenant_id: str, revision_id: UUID) -> tuple[list[UUID], IndexSnapshot | None]:
        """Atomically delete a revision, purge its runs/elements/events/jobs, and advance active snapshot."""
        now = datetime.now(timezone.utc)
        async with self._lock:
            rev = self._revisions.get(revision_id)
            if rev is None or rev.tenant_id != tenant_id:
                raise ResourceNotFoundError("Silinecek revizyon bulunamadı.")

            purged_runs = [
                rid for rid, r in self._runs.items() if r.revision_id == revision_id and r.tenant_id == tenant_id
            ]
            for rid in purged_runs:
                for eid in self._run_elements.pop(rid, []):
                    self._elements.pop(eid, None)
                self._runs.pop(rid, None)

            for jid in [j_id for j_id, j in self._jobs.items() if j.revision_id == revision_id]:
                self._jobs.pop(jid, None)

            self._events.pop(revision_id, None)
            self._revisions.pop(revision_id, None)

            # Update any supersession pointer referencing this deleted revision
            for other_id, other_rev in list(self._revisions.items()):
                if other_rev.supersedes_revision_id == revision_id:
                    self._revisions[other_id] = other_rev.model_copy(update={"supersedes_revision_id": None})

            # Remove revision from all historical snapshot maps & publish a clean active snapshot if needed
            new_active: IndexSnapshot | None = None
            active_id = self._active_snapshots.get(tenant_id)
            active_snap = self._snapshots.get(active_id) if active_id else None
            if active_snap and str(revision_id) in active_snap.revision_run_map:
                next_map = {
                    k: v for k, v in active_snap.revision_run_map.items() if k != str(revision_id)
                }
                manifest_digest = canonical_digest(
                    {
                        "tenant_id": tenant_id,
                        "revision_run_map": next_map,
                        "embedding_model_id": active_snap.embedding_model_id,
                        "embedding_model_revision": active_snap.embedding_model_revision,
                        "sparse_analyzer_version": active_snap.sparse_analyzer_version,
                        "chunker_config_hash": active_snap.chunker_config_hash,
                    }
                )
                new_active = IndexSnapshot(
                    snapshot_id=uuid4(),
                    tenant_id=tenant_id,
                    parent_snapshot_id=active_snap.snapshot_id,
                    revision_run_map=next_map,
                    manifest_digest=manifest_digest,
                    embedding_model_id=active_snap.embedding_model_id,
                    embedding_model_revision=active_snap.embedding_model_revision,
                    sparse_analyzer_version=active_snap.sparse_analyzer_version,
                    chunker_config_hash=active_snap.chunker_config_hash,
                    status="published",
                    created_at=now,
                    published_at=now,
                )
                self._snapshots[active_snap.snapshot_id] = active_snap.model_copy(update={"status": "archived"})
                self._snapshots[new_active.snapshot_id] = new_active
                self._active_snapshots[tenant_id] = new_active.snapshot_id
            elif active_snap:
                new_active = active_snap.model_copy(deep=True)

            return purged_runs, new_active

    async def purge_family(
        self,
        tenant_id: str,
        family_id: UUID,
    ) -> tuple[list[UUID], list[UUID], IndexSnapshot | None]:
        rev_ids = [
            rid
            for rid, r in self._revisions.items()
            if r.tenant_id == tenant_id and r.family_id == family_id
        ]
        all_purged_runs: list[UUID] = []
        last_snap: IndexSnapshot | None = None
        for rid in rev_ids:
            runs, last_snap = await self.purge_revision(tenant_id, rid)
            all_purged_runs.extend(runs)
        async with self._lock:
            fam = self._families.get(family_id)
            if fam is None or fam.tenant_id != tenant_id:
                raise ResourceNotFoundError("Silinecek belge ailesi bulunamadı.")
            self._families.pop(family_id, None)
            if last_snap is None:
                active_id = self._active_snapshots.get(tenant_id)
                if active_id and active_id in self._snapshots:
                    last_snap = self._snapshots[active_id].model_copy(deep=True)
        return rev_ids, all_purged_runs, last_snap
