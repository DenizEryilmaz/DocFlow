"""HTTP-only contract tests for DocFlow_plan.md Stages 1-3 (/v1/sources, /v1/processing-jobs, /v1/packages)."""

from __future__ import annotations

from pathlib import Path
from uuid import UUID

from fastapi.testclient import TestClient

from docflow.api.app import DEFAULT_DEV_TOKENS, create_app
from docflow.packaging.service import SourcePackageService
from examples.rag_consumer import DocFlowHttpRagConsumer
from fixtures.generate_mini_corpus import generate_corpus


def _build_test_client(tmp_path: Path) -> tuple[TestClient, SourcePackageService]:
    pkg_svc = SourcePackageService(storage_dir=tmp_path / "pkg_store")
    app = create_app(token_registry=DEFAULT_DEV_TOKENS, package_service=pkg_svc)
    return TestClient(app), pkg_svc


def test_http_rag_consumer_end_to_end_idempotency_reprocess_delete_and_acl(tmp_path: Path) -> None:
    meta = generate_corpus()
    sample_pdf = Path(__file__).resolve().parents[2] / "fixtures" / "corpus" / "ax200_r1.pdf"
    pdf_bytes = sample_pdf.read_bytes()
    other_pdf = Path(__file__).resolve().parents[2] / "fixtures" / "corpus" / "ax200_r2_a.pdf"
    other_bytes = other_pdf.read_bytes()

    client, pkg_svc = _build_test_client(tmp_path)
    consumer = DocFlowHttpRagConsumer(client, token="dev-tenant-a-admin")

    # 1. Upload with Idempotency-Key -> 201 Created + Location
    src1 = consumer.upload_source(
        filename="ax200_r1.pdf",
        content=pdf_bytes,
        classification="internal",
        metadata={"revision_metadata": {"family_code": "AX-200", "revision_label": "R1"}},
        idempotency_key="idem-src-1",
    )
    source_id = src1["source_id"]

    # Repeat same Idempotency-Key + same payload -> same source_id
    src1_repeat = consumer.upload_source(
        filename="ax200_r1.pdf",
        content=pdf_bytes,
        classification="internal",
        metadata={"revision_metadata": {"family_code": "AX-200", "revision_label": "R1"}},
        idempotency_key="idem-src-1",
    )
    assert src1_repeat["source_id"] == source_id

    # Reuse Idempotency-Key with DIFFERENT payload -> 409 Conflict (application/problem+json)
    conflict_resp = client.post(
        "/v1/sources",
        headers={"Authorization": "Bearer dev-tenant-a-admin", "Idempotency-Key": "idem-src-1"},
        files={"file": ("ax200_r2_a.pdf", other_bytes, "application/pdf")},
        data={"classification": "internal", "metadata_json": "{}"},
    )
    assert conflict_resp.status_code == 409
    assert conflict_resp.headers["content-type"].startswith("application/problem+json")
    assert conflict_resp.json()["code"] == "IDEMPOTENCY_CONFLICT"

    # 2. Trigger processing job -> poll -> verify manifest & SHA-256 files -> ingest once
    job = consumer.trigger_and_wait_job(source_id, profile="fast", idempotency_key="idem-job-1")
    assert job["status"] == "succeeded"
    pkg_id_1 = job["package_id"]
    assert pkg_id_1 is not None

    manifest, elements, chunks = consumer.fetch_and_verify_package(pkg_id_1)
    assert manifest["schema_version"] == "docflow.package.v1"
    assert manifest["quality_status"] == "ready"
    assert len(elements) > 0 and len(chunks) > 0

    assert consumer.index.ingest_package(manifest, chunks) is True
    # Re-ingesting the same package must be a no-op (zero duplicate indexing)
    assert consumer.index.ingest_package(manifest, chunks) is False
    assert consumer.index.ingest_count == 1

    # Search in consumer's own index and jump back to original PDF page preview
    hits = consumer.index.search("AX-200", top_k=3)
    assert len(hits) >= 1
    hit_chunk, _score = hits[0]
    png_bytes = consumer.fetch_page_preview_png(hit_chunk.source_id, hit_chunk.page_numbers[0])
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    # 3. Failed re-processing MUST preserve the last published package
    pkg_svc._fail_next_job_for_source.add(UUID(source_id))
    failed_job = consumer.trigger_and_wait_job(source_id, profile="fast", force_reprocess=True)
    assert failed_job["status"] == "failed"
    assert failed_job["error_code"] == "RUNTIMEERROR"
    # Last good package is still intact and accessible
    src_check = client.get(f"/v1/sources/{source_id}", headers={"Authorization": "Bearer dev-tenant-a-admin"})
    assert src_check.status_code == 200
    assert src_check.json()["latest_package_id"] == pkg_id_1

    # 4. Cross-tenant & role ACL enforcement
    unauth_resp = client.get(f"/v1/packages/{pkg_id_1}", headers={"Authorization": "Bearer dev-tenant-b-admin"})
    assert unauth_resp.status_code == 404
    assert unauth_resp.headers["content-type"].startswith("application/problem+json")

    # 5. Problem+json status codes: 415 Unsupported Media Type, 422 Invalid Metadata
    bad_mime = client.post(
        "/v1/sources",
        headers={"Authorization": "Bearer dev-tenant-a-admin"},
        files={"file": ("malware.exe", b"MZ\x90\x00not-a-pdf", "application/octet-stream")},
        data={"classification": "internal", "metadata_json": "{}"},
    )
    assert bad_mime.status_code == 415
    assert bad_mime.headers["content-type"].startswith("application/problem+json")

    bad_meta = client.post(
        "/v1/sources",
        headers={"Authorization": "Bearer dev-tenant-a-admin"},
        files={"file": ("ax200_r1.pdf", pdf_bytes, "application/pdf")},
        data={"classification": "internal", "metadata_json": "not-json"},
    )
    assert bad_meta.status_code == 422
    assert bad_meta.headers["content-type"].startswith("application/problem+json")

    # 6. DELETE /v1/sources/{source_id} revokes package & preview access and syncs consumer index
    del_resp = client.delete(f"/v1/sources/{source_id}", headers={"Authorization": "Bearer dev-tenant-a-admin"})
    assert del_resp.status_code == 204
    assert client.get(f"/v1/packages/{pkg_id_1}", headers={"Authorization": "Bearer dev-tenant-a-admin"}).status_code == 404
    assert client.get(f"/v1/sources/{source_id}/pages/1/preview", headers={"Authorization": "Bearer dev-tenant-a-admin"}).status_code == 404

    removed = consumer.sync_all_sources()
    assert removed == [source_id]
    assert consumer.index.search("AX-200") == []
