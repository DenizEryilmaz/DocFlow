"""Initial DocFlow core schema: families, revisions, status timeline, jobs, evidence, snapshots, idempotency."""
from __future__ import annotations

from alembic import op

revision = "001_docflow_core"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    statements = [
        """CREATE TABLE document_families (
            family_id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            code text NOT NULL,
            title text NOT NULL,
            document_type text NOT NULL,
            owner text NOT NULL,
            applicability_scope jsonb NOT NULL,
            data_classification text NOT NULL,
            allowed_roles text[] NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (tenant_id, code)
        )""",
        """CREATE TABLE document_revisions (
            revision_id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            family_id uuid NOT NULL REFERENCES document_families(family_id) ON DELETE CASCADE,
            revision_label text NOT NULL,
            source_filename text NOT NULL,
            source_sha256 text NOT NULL,
            mime_type text NOT NULL,
            page_count int NOT NULL,
            issued_at timestamptz,
            valid_from date,
            valid_to date,
            status text NOT NULL,
            retroactive_withdrawn boolean NOT NULL DEFAULT false,
            supersedes_revision_id uuid REFERENCES document_revisions(revision_id),
            applicability jsonb NOT NULL,
            authority_rank int,
            provenance jsonb NOT NULL DEFAULT '{}'::jsonb,
            uploaded_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE (family_id, revision_label)
        )""",
        """CREATE TABLE revision_status_events (
            event_id uuid PRIMARY KEY,
            revision_id uuid NOT NULL REFERENCES document_revisions(revision_id) ON DELETE CASCADE,
            status text NOT NULL,
            effective_at timestamptz NOT NULL,
            actor_id text NOT NULL,
            retroactive_invalidate boolean NOT NULL DEFAULT false,
            reason text NOT NULL DEFAULT ''
        )""",
        "CREATE INDEX idx_rev_events_lookup ON revision_status_events(revision_id, effective_at)",
        """CREATE TABLE ingestion_runs (
            ingestion_run_id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            revision_id uuid NOT NULL REFERENCES document_revisions(revision_id) ON DELETE CASCADE,
            parser_profile text NOT NULL,
            config_hash text NOT NULL,
            element_count int NOT NULL DEFAULT 0,
            manifest_digest text NOT NULL,
            status text NOT NULL DEFAULT 'STAGING',
            created_at timestamptz NOT NULL DEFAULT now()
        )""",
        """CREATE TABLE evidence_elements (
            evidence_id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            family_id uuid NOT NULL REFERENCES document_families(family_id) ON DELETE CASCADE,
            revision_id uuid NOT NULL REFERENCES document_revisions(revision_id) ON DELETE CASCADE,
            ingestion_run_id uuid NOT NULL REFERENCES ingestion_runs(ingestion_run_id) ON DELETE CASCADE,
            ordinal int NOT NULL DEFAULT 0,
            page_number int NOT NULL,
            bbox jsonb,
            section_path text[] NOT NULL,
            element_type text NOT NULL,
            raw_text text NOT NULL,
            normalized_text text NOT NULL,
            identifiers_raw text[] NOT NULL,
            identifiers_exact text[] NOT NULL,
            table_cell jsonb,
            source_hash text NOT NULL,
            parser_name text NOT NULL,
            parser_version text NOT NULL,
            config_hash text NOT NULL,
            confidence double precision,
            quality_flags text[] NOT NULL
        )""",
        "CREATE INDEX idx_evidence_run ON evidence_elements(tenant_id, ingestion_run_id)",
        "CREATE INDEX idx_evidence_exact_ids ON evidence_elements USING GIN (identifiers_exact)",
        """CREATE TABLE index_snapshots (
            snapshot_id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            parent_snapshot_id uuid REFERENCES index_snapshots(snapshot_id),
            revision_run_map jsonb NOT NULL,
            manifest_digest text NOT NULL,
            embedding_model_id text NOT NULL,
            embedding_model_revision text NOT NULL,
            sparse_analyzer_version text NOT NULL,
            chunker_config_hash text NOT NULL,
            status text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            published_at timestamptz
        )""",
        """CREATE TABLE tenant_active_snapshots (
            tenant_id text PRIMARY KEY,
            snapshot_id uuid NOT NULL REFERENCES index_snapshots(snapshot_id),
            updated_at timestamptz NOT NULL DEFAULT now()
        )""",
        """CREATE TABLE ingestion_jobs (
            job_id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            revision_id uuid NOT NULL REFERENCES document_revisions(revision_id) ON DELETE CASCADE,
            status text NOT NULL DEFAULT 'PENDING',
            stage text NOT NULL DEFAULT 'QUEUED',
            worker_id text,
            lease_until timestamptz,
            heartbeat_at timestamptz,
            attempts int NOT NULL DEFAULT 0,
            max_attempts int NOT NULL DEFAULT 3,
            error_code text NOT NULL DEFAULT '',
            error_detail text NOT NULL DEFAULT '',
            published_snapshot_id uuid REFERENCES index_snapshots(snapshot_id),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )""",
        "CREATE INDEX idx_jobs_claim ON ingestion_jobs(status, lease_until, created_at)",
        """CREATE TABLE idempotency_keys (
            tenant_id text NOT NULL,
            actor_id text NOT NULL,
            idem_key text NOT NULL,
            request_digest text NOT NULL,
            response_payload jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (tenant_id, actor_id, idem_key)
        )""",
    ]
    for stmt in statements:
        op.execute(stmt)


def downgrade() -> None:
    raise RuntimeError("Destructive downgrade disabled; restore from verified backup.")
