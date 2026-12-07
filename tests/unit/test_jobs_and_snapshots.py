"""Unit tests for job queue leases, crash recovery, idempotency, and snapshot isolation."""
from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

import pytest

from docflow.core.canonical import canonical_digest, sha256_bytes
from docflow.domain.models import DocumentFamily, DocumentRevision, EvidenceElement, RevisionStatusEvent
from docflow.ingestion.jobs import IllegalJobTransitionError, IngestionJob, validate_job_transition
from docflow.persistence.repository import (
    IdempotencyConflictError,
    InMemoryCatalogRepository,
    StagedIngestionRun,
)


def test_illegal_job_transition_rejected() -> None:
    with pytest.raises(IllegalJobTransitionError):
        validate_job_transition("PENDING", "PUBLISHED")
    with pytest.raises(IllegalJobTransitionError):
        validate_job_transition("PUBLISHED", "CLAIMED")


async def _seed_family_and_revision(repo: InMemoryCatalogRepository) -> tuple[DocumentFamily, DocumentRevision]:
    fam = await repo.create_family(
        DocumentFamily(tenant_id="t1", code="DOC-1", title="Test", document_type="spec", owner="qa")
    )
    rev = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R1",
        source_filename="doc1.pdf",
        source_sha256="a" * 64,
        page_count=1,
        valid_from=date(2026, 1, 1),
        status="approved",
        authority_rank=100,
    )
    ev = RevisionStatusEvent(
        revision_id=rev.revision_id,
        status="approved",
        effective_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        actor_id="qa",
    )
    await repo.create_revision(rev, [ev])
    return fam, rev


async def test_competing_workers_claim_once_and_stale_leases_recover_with_bound() -> None:
    repo = InMemoryCatalogRepository()
    _, rev = await _seed_family_and_revision(repo)
    job = await repo.enqueue_job(IngestionJob(tenant_id="t1", revision_id=rev.revision_id, max_attempts=2))

    t0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=timezone.utc)
    c1, c2 = await asyncio.gather(
        repo.claim_next_job("worker-1", lease_seconds=30, now=t0),
        repo.claim_next_job("worker-2", lease_seconds=30, now=t0),
    )
    claimed = [c for c in (c1, c2) if c is not None]
    assert len(claimed) == 1
    assert claimed[0].job_id == job.job_id
    assert claimed[0].attempts == 1

    # Simulate worker crash (lease expires after 31s) -> recovered back to PENDING, claimed by worker-2 (attempt 2)
    t1 = t0 + timedelta(seconds=31)
    reclaimed = await repo.claim_next_job("worker-2", lease_seconds=30, now=t1)
    assert reclaimed is not None
    assert reclaimed.attempts == 2
    assert reclaimed.worker_id == "worker-2"

    # Simulate second crash exceeding max_attempts=2 -> transitions permanently to FAILED
    t2 = t1 + timedelta(seconds=31)
    none_left = await repo.claim_next_job("worker-3", lease_seconds=30, now=t2)
    assert none_left is None
    final_job = await repo.get_job(job.job_id)
    assert final_job is not None
    assert final_job.status == "FAILED"
    assert final_job.error_code == "LEASE_EXPIRED_MAX_ATTEMPTS"


async def test_idempotency_key_deduplicates_and_rejects_payload_mismatch() -> None:
    repo = InMemoryCatalogRepository()
    calls = 0

    async def op() -> dict[str, int]:
        nonlocal calls
        calls += 1
        return {"created": calls}

    r1 = await repo.run_idempotent("t1", "alice", "idem-key-0001", {"x": 1}, op)
    r2 = await repo.run_idempotent("t1", "alice", "idem-key-0001", {"x": 1}, op)
    assert r1 == r2 == {"created": 1}
    assert calls == 1

    with pytest.raises(IdempotencyConflictError):
        await repo.run_idempotent("t1", "alice", "idem-key-0001", {"x": 2}, op)


async def test_staged_run_is_invisible_until_atomic_snapshot_publish() -> None:
    repo = InMemoryCatalogRepository()
    fam, rev1 = await _seed_family_and_revision(repo)

    # Stage and publish rev1 -> Snapshot S1
    run1_id = uuid4()
    el1 = EvidenceElement(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_id=rev1.revision_id,
        ingestion_run_id=run1_id,
        page_number=1,
        element_type="paragraph",
        raw_text="Approved spec v1",
        normalized_text="Approved spec v1",
        source_hash=sha256_bytes(b"el1"),
        parser_name="test",
        parser_version="1",
        config_hash="c" * 64,
    )
    await repo.stage_ingestion_run(
        StagedIngestionRun(
            ingestion_run_id=run1_id,
            tenant_id="t1",
            revision_id=rev1.revision_id,
            parser_profile="p1",
            config_hash="c" * 64,
            element_count=1,
            manifest_digest=canonical_digest([el1.source_hash]),
        ),
        [el1],
    )
    # Before publish, active snapshot is None!
    assert await repo.get_active_snapshot("t1") is None

    s1 = await repo.publish_revision_run(
        tenant_id="t1",
        revision_id=rev1.revision_id,
        ingestion_run_id=run1_id,
        job_id=None,
        embedding_model_id="m1",
        embedding_model_revision="v1",
        sparse_analyzer_version="s1",
        chunker_config_hash="c" * 64,
    )
    assert (await repo.get_active_snapshot("t1")).snapshot_id == s1.snapshot_id

    # Now create rev2 and stage run2 WITHOUT publishing -> active snapshot MUST remain S1 without rev2!
    rev2 = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R2",
        source_filename="doc2.pdf",
        source_sha256="b" * 64,
        page_count=1,
        valid_from=date(2026, 6, 1),
        status="approved",
        authority_rank=100,
    )
    await repo.create_revision(
        rev2,
        [
            RevisionStatusEvent(
                revision_id=rev2.revision_id,
                status="approved",
                effective_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
                actor_id="qa",
            )
        ],
    )
    run2_id = uuid4()
    el2 = EvidenceElement(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_id=rev2.revision_id,
        ingestion_run_id=run2_id,
        page_number=1,
        element_type="paragraph",
        raw_text="Unpublished staged text",
        normalized_text="Unpublished staged text",
        source_hash=sha256_bytes(b"el2"),
        parser_name="test",
        parser_version="1",
        config_hash="c" * 64,
    )
    await repo.stage_ingestion_run(
        StagedIngestionRun(
            ingestion_run_id=run2_id,
            tenant_id="t1",
            revision_id=rev2.revision_id,
            parser_profile="p1",
            config_hash="c" * 64,
            element_count=1,
            manifest_digest=canonical_digest([el2.source_hash]),
        ),
        [el2],
    )
    active_still_s1 = await repo.get_active_snapshot("t1")
    assert active_still_s1 is not None
    assert active_still_s1.snapshot_id == s1.snapshot_id
    assert str(rev2.revision_id) not in active_still_s1.revision_run_map
