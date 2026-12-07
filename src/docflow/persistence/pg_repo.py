"""PostgreSQL asyncpg repository with SKIP LOCKED job claiming, advisory-lock idempotency, and atomic snapshots."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from uuid import UUID, uuid4

import asyncpg

from docflow.core.canonical import canonical_digest, canonical_json
from docflow.domain.models import (
    ApplicabilityScope,
    BoundingBox,
    DocumentFamily,
    DocumentRevision,
    EvidenceElement,
    IndexSnapshot,
    JobStatus,
    RevisionStatusEvent,
    TableCellData,
)
from docflow.ingestion.jobs import IngestionJob, validate_job_transition
from docflow.persistence.repository import (
    IdempotencyConflictError,
    MixedSnapshotModelError,
    ResourceNotFoundError,
    StagedIngestionRun,
)


async def _init_codec(conn: asyncpg.Connection) -> None:
    await conn.set_type_codec(
        "jsonb",
        encoder=canonical_json,
        decoder=json.loads,
        schema="pg_catalog",
    )


async def create_pg_pool(dsn: str) -> asyncpg.Pool:
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=10, init=_init_codec, command_timeout=60)
    ver = await pool.fetchval("SELECT version_num FROM alembic_version")
    if ver != "001_docflow_core":
        await pool.close()
        raise RuntimeError(f"Expected migration 001_docflow_core, got {ver!r}")
    return pool


class PostgresCatalogRepository:
    """Production PostgreSQL backing store for DocFlow."""

    def __init__(self, pool: asyncpg.Pool):
        self.pool = pool

    async def run_idempotent(
        self,
        tenant_id: str,
        actor_id: str,
        idem_key: str,
        request_payload: Any,
        operation: Callable[[], Any],
    ) -> dict[str, Any]:
        digest = canonical_digest(request_payload)
        lock_token = canonical_digest([tenant_id, actor_id, idem_key])
        async with self.pool.acquire() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", lock_token)
            row = await c.fetchrow(
                "SELECT request_digest, response_payload FROM idempotency_keys WHERE tenant_id=$1 AND actor_id=$2 AND idem_key=$3",
                tenant_id,
                actor_id,
                idem_key,
            )
            if row is not None:
                if row["request_digest"] != digest:
                    raise IdempotencyConflictError(
                        "Aynı Idempotency-Key farklı istek içeriğiyle yeniden kullanılamaz."
                    )
                return dict(row["response_payload"])
            result = await operation()
            await c.execute(
                "INSERT INTO idempotency_keys(tenant_id, actor_id, idem_key, request_digest, response_payload) VALUES($1,$2,$3,$4,$5)",
                tenant_id,
                actor_id,
                idem_key,
                digest,
                result,
            )
            return result

    async def create_family(self, family: DocumentFamily) -> DocumentFamily:
        await self.pool.execute(
            """INSERT INTO document_families(
                family_id, tenant_id, code, title, document_type, owner,
                applicability_scope, data_classification, allowed_roles, created_at
            ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)""",
            family.family_id,
            family.tenant_id,
            family.code,
            family.title,
            family.document_type,
            family.owner,
            family.applicability_scope.model_dump(mode="json"),
            family.data_classification,
            family.allowed_roles,
            family.created_at,
        )
        return family

    async def get_family(self, family_id: UUID) -> DocumentFamily | None:
        row = await self.pool.fetchrow("SELECT * FROM document_families WHERE family_id=$1", family_id)
        if not row:
            return None
        return DocumentFamily(
            family_id=row["family_id"],
            tenant_id=row["tenant_id"],
            code=row["code"],
            title=row["title"],
            document_type=row["document_type"],
            owner=row["owner"],
            applicability_scope=ApplicabilityScope(**row["applicability_scope"]),
            data_classification=row["data_classification"],
            allowed_roles=list(row["allowed_roles"]),
            created_at=row["created_at"],
        )

    async def list_families(self, tenant_id: str) -> list[DocumentFamily]:
        rows = await self.pool.fetch(
            "SELECT * FROM document_families WHERE tenant_id=$1 ORDER BY created_at ASC",
            tenant_id,
        )
        return [
            DocumentFamily(
                family_id=r["family_id"],
                tenant_id=r["tenant_id"],
                code=r["code"],
                title=r["title"],
                document_type=r["document_type"],
                owner=r["owner"],
                applicability_scope=ApplicabilityScope(**r["applicability_scope"]),
                data_classification=r["data_classification"],
                allowed_roles=list(r["allowed_roles"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def create_revision(
        self,
        revision: DocumentRevision,
        initial_events: list[RevisionStatusEvent],
    ) -> DocumentRevision:
        async with self.pool.acquire() as c, c.transaction():
            fam_tenant = await c.fetchval(
                "SELECT tenant_id FROM document_families WHERE family_id=$1",
                revision.family_id,
            )
            if fam_tenant != revision.tenant_id:
                raise ResourceNotFoundError("Belge ailesi bulunamadı veya kiracı uyuşmuyor.")
            if revision.supersedes_revision_id is not None:
                sup_row = await c.fetchrow(
                    "SELECT tenant_id, family_id FROM document_revisions WHERE revision_id=$1",
                    revision.supersedes_revision_id,
                )
                if sup_row is None or sup_row["tenant_id"] != revision.tenant_id or sup_row["family_id"] != revision.family_id:
                    raise ValueError("Supersede edilen revizyon aynı kiracı ve belge ailesinde bulunmalıdır.")
            await c.execute(
                """INSERT INTO document_revisions(
                    revision_id, tenant_id, family_id, revision_label, source_filename,
                    source_sha256, mime_type, page_count, issued_at, valid_from, valid_to,
                    status, retroactive_withdrawn, supersedes_revision_id, applicability,
                    authority_rank, provenance, uploaded_at
                ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)""",
                revision.revision_id,
                revision.tenant_id,
                revision.family_id,
                revision.revision_label,
                revision.source_filename,
                revision.source_sha256,
                revision.mime_type,
                revision.page_count,
                revision.issued_at,
                revision.valid_from,
                revision.valid_to,
                revision.status,
                revision.retroactive_withdrawn,
                revision.supersedes_revision_id,
                revision.applicability.model_dump(mode="json"),
                revision.authority_rank,
                revision.provenance,
                revision.uploaded_at,
            )
            for ev in initial_events:
                await c.execute(
                    """INSERT INTO revision_status_events(
                        event_id, revision_id, status, effective_at, actor_id, retroactive_invalidate, reason
                    ) VALUES($1,$2,$3,$4,$5,$6,$7)""",
                    ev.event_id,
                    ev.revision_id,
                    ev.status,
                    ev.effective_at,
                    ev.actor_id,
                    ev.retroactive_invalidate,
                    ev.reason,
                )
        return revision

    @staticmethod
    def _row_to_revision(r: asyncpg.Record) -> DocumentRevision:
        return DocumentRevision(
            revision_id=r["revision_id"],
            tenant_id=r["tenant_id"],
            family_id=r["family_id"],
            revision_label=r["revision_label"],
            source_filename=r["source_filename"],
            source_sha256=r["source_sha256"],
            mime_type=r["mime_type"],
            page_count=r["page_count"],
            issued_at=r["issued_at"],
            valid_from=r["valid_from"],
            valid_to=r["valid_to"],
            status=r["status"],
            retroactive_withdrawn=r["retroactive_withdrawn"],
            supersedes_revision_id=r["supersedes_revision_id"],
            applicability=ApplicabilityScope(**r["applicability"]),
            authority_rank=r["authority_rank"],
            provenance=dict(r["provenance"]),
            uploaded_at=r["uploaded_at"],
        )

    async def get_revision(self, revision_id: UUID) -> DocumentRevision | None:
        r = await self.pool.fetchrow("SELECT * FROM document_revisions WHERE revision_id=$1", revision_id)
        return self._row_to_revision(r) if r else None

    async def list_revisions(self, tenant_id: str, family_id: UUID | None = None) -> list[DocumentRevision]:
        if family_id is None:
            rows = await self.pool.fetch(
                "SELECT * FROM document_revisions WHERE tenant_id=$1 ORDER BY uploaded_at ASC",
                tenant_id,
            )
        else:
            rows = await self.pool.fetch(
                "SELECT * FROM document_revisions WHERE tenant_id=$1 AND family_id=$2 ORDER BY uploaded_at ASC",
                tenant_id,
                family_id,
            )
        return [self._row_to_revision(r) for r in rows]

    async def append_status_event(self, event: RevisionStatusEvent) -> None:
        async with self.pool.acquire() as c, c.transaction():
            updated = await c.execute(
                """UPDATE document_revisions
                   SET status=$2, retroactive_withdrawn = retroactive_withdrawn OR ($2='withdrawn' AND $3)
                   WHERE revision_id=$1""",
                event.revision_id,
                event.status,
                event.retroactive_invalidate,
            )
            if updated == "UPDATE 0":
                raise ResourceNotFoundError("Revizyon bulunamadı.")
            await c.execute(
                """INSERT INTO revision_status_events(
                    event_id, revision_id, status, effective_at, actor_id, retroactive_invalidate, reason
                ) VALUES($1,$2,$3,$4,$5,$6,$7)""",
                event.event_id,
                event.revision_id,
                event.status,
                event.effective_at,
                event.actor_id,
                event.retroactive_invalidate,
                event.reason,
            )

    async def get_status_events(self, revision_ids: list[UUID]) -> dict[UUID, list[RevisionStatusEvent]]:
        if not revision_ids:
            return {}
        rows = await self.pool.fetch(
            "SELECT * FROM revision_status_events WHERE revision_id = ANY($1::uuid[]) ORDER BY effective_at ASC",
            revision_ids,
        )
        out: dict[UUID, list[RevisionStatusEvent]] = {rid: [] for rid in revision_ids}
        for r in rows:
            out.setdefault(r["revision_id"], []).append(
                RevisionStatusEvent(
                    event_id=r["event_id"],
                    revision_id=r["revision_id"],
                    status=r["status"],
                    effective_at=r["effective_at"],
                    actor_id=r["actor_id"],
                    retroactive_invalidate=r["retroactive_invalidate"],
                    reason=r["reason"],
                )
            )
        return out

    @staticmethod
    def _row_to_job(r: asyncpg.Record) -> IngestionJob:
        return IngestionJob(
            job_id=r["job_id"],
            tenant_id=r["tenant_id"],
            revision_id=r["revision_id"],
            status=r["status"],
            stage=r["stage"],
            worker_id=r["worker_id"],
            lease_until=r["lease_until"],
            heartbeat_at=r["heartbeat_at"],
            attempts=r["attempts"],
            max_attempts=r["max_attempts"],
            error_code=r["error_code"],
            error_detail=r["error_detail"],
            published_snapshot_id=r["published_snapshot_id"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )

    async def enqueue_job(self, job: IngestionJob) -> IngestionJob:
        async with self.pool.acquire() as c, c.transaction():
            existing = await c.fetchrow(
                """SELECT * FROM ingestion_jobs
                   WHERE tenant_id=$1 AND revision_id=$2
                     AND status IN ('PENDING','CLAIMED','PREFLIGHT','PARSING','EMBEDDING','STAGING')
                   LIMIT 1 FOR UPDATE""",
                job.tenant_id,
                job.revision_id,
            )
            if existing:
                return self._row_to_job(existing)
            await c.execute(
                """INSERT INTO ingestion_jobs(
                    job_id, tenant_id, revision_id, status, stage, max_attempts, created_at, updated_at
                ) VALUES($1,$2,$3,$4,$5,$6,$7,$8)""",
                job.job_id,
                job.tenant_id,
                job.revision_id,
                job.status,
                job.stage,
                job.max_attempts,
                job.created_at,
                job.updated_at,
            )
            return job

    async def get_job(self, job_id: UUID) -> IngestionJob | None:
        r = await self.pool.fetchrow("SELECT * FROM ingestion_jobs WHERE job_id=$1", job_id)
        return self._row_to_job(r) if r else None

    async def recover_expired_leases(self, *, now: datetime | None = None) -> list[IngestionJob]:
        ref = now or datetime.now(timezone.utc)
        async with self.pool.acquire() as c, c.transaction():
            rows = await c.fetch(
                """SELECT * FROM ingestion_jobs
                   WHERE status IN ('CLAIMED','PREFLIGHT','PARSING','EMBEDDING','STAGING')
                     AND lease_until IS NOT NULL AND lease_until <= $1
                   FOR UPDATE SKIP LOCKED""",
                ref,
            )
            recovered: list[IngestionJob] = []
            for r in rows:
                exhausted = r["attempts"] >= r["max_attempts"]
                new_status = "FAILED" if exhausted else "PENDING"
                new_stage = "LEASE_EXHAUSTED" if exhausted else "REQUEUED_AFTER_LEASE_EXPIRY"
                code = "LEASE_EXPIRED_MAX_ATTEMPTS" if exhausted else "LEASE_EXPIRED"
                updated = await c.fetchrow(
                    """UPDATE ingestion_jobs
                       SET status=$2, stage=$3, worker_id=NULL, lease_until=NULL,
                           error_code=$4, updated_at=$5
                       WHERE job_id=$1 RETURNING *""",
                    r["job_id"],
                    new_status,
                    new_stage,
                    code,
                    ref,
                )
                recovered.append(self._row_to_job(updated))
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
        deadline = ref + timedelta(seconds=lease_seconds)
        async with self.pool.acquire() as c, c.transaction():
            row = await c.fetchrow(
                """SELECT * FROM ingestion_jobs
                   WHERE status='PENDING'
                   ORDER BY created_at ASC
                   LIMIT 1 FOR UPDATE SKIP LOCKED"""
            )
            if not row:
                return None
            claimed = await c.fetchrow(
                """UPDATE ingestion_jobs
                   SET status='CLAIMED', stage='CLAIMED', worker_id=$2,
                       attempts=attempts+1, heartbeat_at=$3, lease_until=$4, updated_at=$3
                   WHERE job_id=$1 RETURNING *""",
                row["job_id"],
                worker_id,
                ref,
                deadline,
            )
            return self._row_to_job(claimed)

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
        deadline = ref + timedelta(seconds=lease_seconds)
        async with self.pool.acquire() as c, c.transaction():
            row = await c.fetchrow("SELECT * FROM ingestion_jobs WHERE job_id=$1 FOR UPDATE", job_id)
            if not row:
                raise ResourceNotFoundError("İş bulunamadı.")
            if row["worker_id"] != worker_id or row["lease_until"] is None or row["lease_until"] <= ref:
                raise PermissionError("İş kirası geçersiz veya süresi dolmuş.")
            new_status = validate_job_transition(row["status"], status) if status and status != row["status"] else row["status"]
            updated = await c.fetchrow(
                """UPDATE ingestion_jobs
                   SET status=$2, stage=$3, heartbeat_at=$4, lease_until=$5, updated_at=$4
                   WHERE job_id=$1 RETURNING *""",
                job_id,
                new_status,
                stage or row["stage"],
                ref,
                deadline,
            )
            return self._row_to_job(updated)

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
        async with self.pool.acquire() as c, c.transaction():
            row = await c.fetchrow("SELECT * FROM ingestion_jobs WHERE job_id=$1 FOR UPDATE", job_id)
            if not row:
                raise ResourceNotFoundError("İş bulunamadı.")
            if row["worker_id"] != worker_id:
                raise PermissionError("İş kirası bu işçiye ait değil.")
            can_retry = retryable and row["attempts"] < row["max_attempts"]
            target: JobStatus = "PENDING" if can_retry else "FAILED"
            validate_job_transition(row["status"], target)
            updated = await c.fetchrow(
                """UPDATE ingestion_jobs
                   SET status=$2, stage=$3, worker_id=NULL, lease_until=NULL,
                       error_code=$4, error_detail=$5, updated_at=$6
                   WHERE job_id=$1 RETURNING *""",
                job_id,
                target,
                "RETRY_QUEUED" if can_retry else "FAILED",
                error_code,
                error_detail,
                ref,
            )
            return self._row_to_job(updated)

    async def stage_ingestion_run(
        self,
        run: StagedIngestionRun,
        elements: list[EvidenceElement],
    ) -> StagedIngestionRun:
        expected_digest = canonical_digest([el.source_hash for el in elements])
        if run.manifest_digest != expected_digest or run.element_count != len(elements):
            raise ValueError("Staged run manifest özeti veya eleman sayısı doğrulanamadı.")
        async with self.pool.acquire() as c, c.transaction():
            await c.execute(
                """INSERT INTO ingestion_runs(
                    ingestion_run_id, tenant_id, revision_id, parser_profile,
                    config_hash, element_count, manifest_digest, status, created_at
                ) VALUES($1,$2,$3,$4,$5,$6,$7,'STAGING',$8)""",
                run.ingestion_run_id,
                run.tenant_id,
                run.revision_id,
                run.parser_profile,
                run.config_hash,
                run.element_count,
                run.manifest_digest,
                run.created_at,
            )
            for ord_idx, el in enumerate(elements):
                await c.execute(
                    """INSERT INTO evidence_elements(
                        evidence_id, tenant_id, family_id, revision_id, ingestion_run_id,
                        ordinal, page_number, bbox, section_path, element_type, raw_text, normalized_text,
                        identifiers_raw, identifiers_exact, table_cell, source_hash,
                        parser_name, parser_version, config_hash, confidence, quality_flags
                    ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21)""",
                    el.evidence_id,
                    el.tenant_id,
                    el.family_id,
                    el.revision_id,
                    el.ingestion_run_id,
                    ord_idx,
                    el.page_number,
                    el.bbox.model_dump(mode="json") if el.bbox else None,
                    el.section_path,
                    el.element_type,
                    el.raw_text,
                    el.normalized_text,
                    el.identifiers_raw,
                    el.identifiers_exact,
                    el.table_cell.model_dump(mode="json") if el.table_cell else None,
                    el.source_hash,
                    el.parser_name,
                    el.parser_version,
                    el.config_hash,
                    el.confidence,
                    el.quality_flags,
                )
        return run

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
        now = datetime.now(timezone.utc)
        async with self.pool.acquire() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtextextended($1, 1))", tenant_id)
            run_row = await c.fetchrow(
                "SELECT * FROM ingestion_runs WHERE ingestion_run_id=$1 AND tenant_id=$2 AND revision_id=$3 FOR UPDATE",
                ingestion_run_id,
                tenant_id,
                revision_id,
            )
            if not run_row:
                raise ResourceNotFoundError("Yayınlanacak staged ingestion run bulunamadı.")
            hash_rows = await c.fetch(
                "SELECT source_hash FROM evidence_elements WHERE ingestion_run_id=$1 ORDER BY ordinal ASC",
                ingestion_run_id,
            )
            stored_hashes = [hr["source_hash"] for hr in hash_rows]
            if len(stored_hashes) != run_row["element_count"] or canonical_digest(stored_hashes) != run_row["manifest_digest"]:
                raise ValueError("Kanıt elemanı sayısı veya manifest SHA-256 özeti uyuşmuyor.")

            active_sid = await c.fetchval(
                "SELECT snapshot_id FROM tenant_active_snapshots WHERE tenant_id=$1",
                tenant_id,
            )
            next_map: dict[str, str] = {}
            if active_sid:
                parent_row = await c.fetchrow("SELECT * FROM index_snapshots WHERE snapshot_id=$1", active_sid)
                next_map = dict(parent_row["revision_run_map"])
                other_revs = set(next_map.keys()) - {str(revision_id)}
                if other_revs and (
                    parent_row["embedding_model_id"] != embedding_model_id
                    or parent_row["sparse_analyzer_version"] != sparse_analyzer_version
                ):
                    raise MixedSnapshotModelError(
                        "Aktif snapshot farklı bir embedding veya sparse analizör modeliyle oluşturulmuş; "
                        "karışık (mixed) snapshot yayınlanamaz."
                    )
                await c.execute("UPDATE index_snapshots SET status='archived' WHERE snapshot_id=$1", active_sid)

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
                parent_snapshot_id=active_sid,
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
            await c.execute(
                """INSERT INTO index_snapshots(
                    snapshot_id, tenant_id, parent_snapshot_id, revision_run_map, manifest_digest,
                    embedding_model_id, embedding_model_revision, sparse_analyzer_version,
                    chunker_config_hash, status, created_at, published_at
                ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,'published',$10,$11)""",
                snap.snapshot_id,
                snap.tenant_id,
                snap.parent_snapshot_id,
                snap.revision_run_map,
                snap.manifest_digest,
                snap.embedding_model_id,
                snap.embedding_model_revision,
                snap.sparse_analyzer_version,
                snap.chunker_config_hash,
                snap.created_at,
                snap.published_at,
            )
            await c.execute(
                """INSERT INTO tenant_active_snapshots(tenant_id, snapshot_id, updated_at)
                   VALUES($1, $2, $3)
                   ON CONFLICT (tenant_id) DO UPDATE SET snapshot_id=$2, updated_at=$3""",
                tenant_id,
                snap.snapshot_id,
                now,
            )
            await c.execute("UPDATE ingestion_runs SET status='PUBLISHED' WHERE ingestion_run_id=$1", ingestion_run_id)
            if job_id is not None:
                j_row = await c.fetchrow("SELECT status FROM ingestion_jobs WHERE job_id=$1 FOR UPDATE", job_id)
                validate_job_transition(j_row["status"], "PUBLISHED")
                await c.execute(
                    """UPDATE ingestion_jobs
                       SET status='PUBLISHED', stage='PUBLISHED', worker_id=NULL, lease_until=NULL,
                           published_snapshot_id=$2, updated_at=$3
                       WHERE job_id=$1""",
                    job_id,
                    snap.snapshot_id,
                    now,
                )
            return snap

    @staticmethod
    def _row_to_snapshot(r: asyncpg.Record) -> IndexSnapshot:
        return IndexSnapshot(
            snapshot_id=r["snapshot_id"],
            tenant_id=r["tenant_id"],
            parent_snapshot_id=r["parent_snapshot_id"],
            revision_run_map=dict(r["revision_run_map"]),
            manifest_digest=r["manifest_digest"],
            embedding_model_id=r["embedding_model_id"],
            embedding_model_revision=r["embedding_model_revision"],
            sparse_analyzer_version=r["sparse_analyzer_version"],
            chunker_config_hash=r["chunker_config_hash"],
            status=r["status"],
            created_at=r["created_at"],
            published_at=r["published_at"],
        )

    async def get_active_snapshot(self, tenant_id: str) -> IndexSnapshot | None:
        r = await self.pool.fetchrow(
            """SELECT s.* FROM tenant_active_snapshots t
               JOIN index_snapshots s ON s.snapshot_id = t.snapshot_id
               WHERE t.tenant_id=$1""",
            tenant_id,
        )
        return self._row_to_snapshot(r) if r else None

    async def get_snapshot(self, snapshot_id: UUID) -> IndexSnapshot | None:
        r = await self.pool.fetchrow("SELECT * FROM index_snapshots WHERE snapshot_id=$1", snapshot_id)
        return self._row_to_snapshot(r) if r else None

    @staticmethod
    def _row_to_evidence(r: asyncpg.Record) -> EvidenceElement:
        return EvidenceElement(
            evidence_id=r["evidence_id"],
            tenant_id=r["tenant_id"],
            family_id=r["family_id"],
            revision_id=r["revision_id"],
            ingestion_run_id=r["ingestion_run_id"],
            page_number=r["page_number"],
            bbox=BoundingBox(**r["bbox"]) if r["bbox"] else None,
            section_path=list(r["section_path"]),
            element_type=r["element_type"],
            raw_text=r["raw_text"],
            normalized_text=r["normalized_text"],
            identifiers_raw=list(r["identifiers_raw"]),
            identifiers_exact=list(r["identifiers_exact"]),
            table_cell=TableCellData(**r["table_cell"]) if r["table_cell"] else None,
            source_hash=r["source_hash"],
            parser_name=r["parser_name"],
            parser_version=r["parser_version"],
            config_hash=r["config_hash"],
            confidence=r["confidence"],
            quality_flags=list(r["quality_flags"]),
        )

    async def get_evidence(self, evidence_id: UUID) -> EvidenceElement | None:
        r = await self.pool.fetchrow("SELECT * FROM evidence_elements WHERE evidence_id=$1", evidence_id)
        return self._row_to_evidence(r) if r else None

    async def list_evidence_for_runs(
        self,
        tenant_id: str,
        ingestion_run_ids: list[UUID],
    ) -> list[EvidenceElement]:
        if not ingestion_run_ids:
            return []
        rows = await self.pool.fetch(
            "SELECT * FROM evidence_elements WHERE tenant_id=$1 AND ingestion_run_id = ANY($2::uuid[])",
            tenant_id,
            ingestion_run_ids,
        )
        return [self._row_to_evidence(r) for r in rows]

    async def purge_revision(self, tenant_id: str, revision_id: UUID) -> tuple[list[UUID], IndexSnapshot | None]:
        now = datetime.now(timezone.utc)
        async with self.pool.acquire() as c, c.transaction():
            await c.execute("SELECT pg_advisory_xact_lock(hashtextextended($1, 1))", tenant_id)
            rev_row = await c.fetchrow(
                "SELECT revision_id FROM document_revisions WHERE revision_id=$1 AND tenant_id=$2 FOR UPDATE",
                revision_id,
                tenant_id,
            )
            if not rev_row:
                raise ResourceNotFoundError("Silinecek revizyon bulunamadı.")
            run_rows = await c.fetch(
                "SELECT ingestion_run_id FROM ingestion_runs WHERE revision_id=$1 AND tenant_id=$2",
                revision_id,
                tenant_id,
            )
            purged_runs = [r["ingestion_run_id"] for r in run_rows]
            await c.execute(
                "UPDATE document_revisions SET supersedes_revision_id=NULL WHERE supersedes_revision_id=$1",
                revision_id,
            )
            await c.execute("DELETE FROM document_revisions WHERE revision_id=$1", revision_id)

            active_sid = await c.fetchval(
                "SELECT snapshot_id FROM tenant_active_snapshots WHERE tenant_id=$1",
                tenant_id,
            )
            new_active: IndexSnapshot | None = None
            if active_sid:
                active_row = await c.fetchrow("SELECT * FROM index_snapshots WHERE snapshot_id=$1", active_sid)
                active_snap = self._row_to_snapshot(active_row)
                if str(revision_id) in active_snap.revision_run_map:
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
                    await c.execute("UPDATE index_snapshots SET status='archived' WHERE snapshot_id=$1", active_sid)
                    await c.execute(
                        """INSERT INTO index_snapshots(
                            snapshot_id, tenant_id, parent_snapshot_id, revision_run_map, manifest_digest,
                            embedding_model_id, embedding_model_revision, sparse_analyzer_version,
                            chunker_config_hash, status, created_at, published_at
                        ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,'published',$10,$11)""",
                        new_active.snapshot_id,
                        new_active.tenant_id,
                        new_active.parent_snapshot_id,
                        new_active.revision_run_map,
                        new_active.manifest_digest,
                        new_active.embedding_model_id,
                        new_active.embedding_model_revision,
                        new_active.sparse_analyzer_version,
                        new_active.chunker_config_hash,
                        new_active.created_at,
                        new_active.published_at,
                    )
                    await c.execute(
                        "UPDATE tenant_active_snapshots SET snapshot_id=$2, updated_at=$3 WHERE tenant_id=$1",
                        tenant_id,
                        new_active.snapshot_id,
                        now,
                    )
                else:
                    new_active = active_snap
            return purged_runs, new_active

    async def purge_family(
        self,
        tenant_id: str,
        family_id: UUID,
    ) -> tuple[list[UUID], list[UUID], IndexSnapshot | None]:
        revs = await self.list_revisions(tenant_id, family_id)
        rev_ids = [r.revision_id for r in revs]
        all_purged_runs: list[UUID] = []
        last_snap: IndexSnapshot | None = None
        for rid in rev_ids:
            runs, last_snap = await self.purge_revision(tenant_id, rid)
            all_purged_runs.extend(runs)
        async with self.pool.acquire() as c, c.transaction():
            res = await c.execute(
                "DELETE FROM document_families WHERE family_id=$1 AND tenant_id=$2",
                family_id,
                tenant_id,
            )
            if res == "DELETE 0":
                raise ResourceNotFoundError("Silinecek belge ailesi bulunamadı.")
        if last_snap is None:
            last_snap = await self.get_active_snapshot(tenant_id)
        return rev_ids, all_purged_runs, last_snap
