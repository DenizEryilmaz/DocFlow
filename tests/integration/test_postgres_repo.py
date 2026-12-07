"""PostgreSQL integration tests (executes when DOCFLOW_TEST_POSTGRES=1)."""
from __future__ import annotations

import asyncio
import os
from datetime import date, datetime, timezone
from uuid import uuid4

import pytest

from docflow.core.canonical import canonical_digest, sha256_bytes
from docflow.domain.models import DocumentFamily, DocumentRevision, EvidenceElement, RevisionStatusEvent
from docflow.ingestion.jobs import IngestionJob
from docflow.persistence.pg_repo import PostgresCatalogRepository, create_pg_pool
from docflow.persistence.repository import StagedIngestionRun

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        os.getenv("DOCFLOW_TEST_POSTGRES") != "1",
        reason="Set DOCFLOW_TEST_POSTGRES=1 (or run compose.test.yaml) to run live PostgreSQL tests.",
    ),
]


async def test_postgres_skip_locked_snapshot_publish_and_purge() -> None:
    pool = await create_pg_pool(os.environ["DOCFLOW_DATABASE_URL"])
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "TRUNCATE idempotency_keys, tenant_active_snapshots, index_snapshots, "
                "evidence_elements, ingestion_runs, ingestion_jobs, revision_status_events, "
                "document_revisions, document_families CASCADE"
            )
        repo = PostgresCatalogRepository(pool)
        fam = await repo.create_family(
            DocumentFamily(tenant_id="pg_t1", code="PG-100", title="PG Spec", document_type="manual", owner="qa")
        )
        rev = DocumentRevision(
            tenant_id="pg_t1",
            family_id=fam.family_id,
            revision_label="R1",
            source_filename="pg100.pdf",
            source_sha256="1" * 64,
            page_count=1,
            valid_from=date(2026, 1, 1),
            status="approved",
            authority_rank=100,
        )
        await repo.create_revision(
            rev,
            [
                RevisionStatusEvent(
                    revision_id=rev.revision_id,
                    status="approved",
                    effective_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                    actor_id="qa",
                )
            ],
        )
        job = await repo.enqueue_job(IngestionJob(tenant_id="pg_t1", revision_id=rev.revision_id))

        c1, c2 = await asyncio.gather(
            repo.claim_next_job("pg-w1"),
            repo.claim_next_job("pg-w2"),
        )
        winners = [c for c in (c1, c2) if c is not None]
        assert len(winners) == 1
        winner = winners[0]
        assert winner.worker_id is not None
        for next_st in ("PREFLIGHT", "PARSING", "EMBEDDING", "STAGING"):
            await repo.heartbeat_job(job.job_id, winner.worker_id, status=next_st, stage=next_st)  # type: ignore[arg-type]

        run_id = uuid4()
        el = EvidenceElement(
            tenant_id="pg_t1",
            family_id=fam.family_id,
            revision_id=rev.revision_id,
            ingestion_run_id=run_id,
            page_number=1,
            element_type="paragraph",
            raw_text="PG-100 max pressure 40 bar",
            normalized_text="PG-100 max pressure 40 bar",
            identifiers_raw=["PG-100"],
            identifiers_exact=["PG-100"],
            source_hash=sha256_bytes(b"pg-el-1"),
            parser_name="test",
            parser_version="1",
            config_hash="c" * 64,
        )
        await repo.stage_ingestion_run(
            StagedIngestionRun(
                ingestion_run_id=run_id,
                tenant_id="pg_t1",
                revision_id=rev.revision_id,
                parser_profile="baseline",
                config_hash="c" * 64,
                element_count=1,
                manifest_digest=canonical_digest([el.source_hash]),
            ),
            [el],
        )
        snap = await repo.publish_revision_run(
            tenant_id="pg_t1",
            revision_id=rev.revision_id,
            ingestion_run_id=run_id,
            job_id=job.job_id,
            embedding_model_id="m1",
            embedding_model_revision="v1",
            sparse_analyzer_version="s1",
            chunker_config_hash="c" * 64,
        )
        assert (await repo.get_active_snapshot("pg_t1")).snapshot_id == snap.snapshot_id

        purged_runs, next_snap = await repo.purge_revision("pg_t1", rev.revision_id)
        assert purged_runs == [run_id]
        assert next_snap is not None
        assert str(rev.revision_id) not in next_snap.revision_run_map
        assert await repo.get_evidence(el.evidence_id) is None
    finally:
        await pool.close()
