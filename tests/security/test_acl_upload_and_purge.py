"""Security tests for DocFlow: file magic/active-PDF/bomb checks, cross-tenant ACL, dev-token gate, and hard purge."""

from __future__ import annotations

import io
from pathlib import Path
from uuid import uuid4

import fitz
import httpx
import pytest
from PIL import Image

from docflow.api.app import DEFAULT_DEV_TOKENS, create_app
from docflow.core.runtime import load_tokens_from_env
from docflow.ingestion.store import ArtifactIntegrityError, ImmutableArtifactStore
from docflow.packaging.service import SourcePackageService
from docflow.security.upload_guard import (
    FileSecurityError,
    SecurityLimits,
    validate_upload_bytes,
)


def _make_clean_pdf(text: str = "AX-900 Basınç Sınırı: 25 bar") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 80), text, fontsize=12)
    return doc.tobytes()


def test_upload_guard_blocks_magic_spoof_traversal_active_js_and_image_bombs() -> None:
    with pytest.raises(FileSecurityError) as exc1:
        validate_upload_bytes(b"<html>not a pdf</html>", "manual.pdf")
    assert exc1.value.code == "UNSUPPORTED_MAGIC_BYTES"

    with pytest.raises(FileSecurityError) as exc2:
        validate_upload_bytes(_make_clean_pdf(), "../etc/passwd.pdf")
    assert exc2.value.code == "INVALID_FILENAME"

    malicious_pdf = _make_clean_pdf() + b"\n<< /S /JavaScript /JS (app.alert(1)) >>"
    with pytest.raises(FileSecurityError) as exc3:
        validate_upload_bytes(malicious_pdf, "evil.pdf")
    assert exc3.value.code == "ACTIVE_PDF_CONTENT"

    img = Image.new("RGB", (600, 600), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    with pytest.raises(FileSecurityError) as exc4:
        validate_upload_bytes(
            buf.getvalue(),
            "huge.png",
            limits=SecurityLimits(max_image_pixels=100_000, max_image_dimension=500),
        )
    assert exc4.value.code in ("IMAGE_DIMENSIONS_EXCEEDED", "IMAGE_BOMB")


def test_immutable_artifact_store_detects_tampering_and_blocks_traversal(tmp_path: Path) -> None:
    store = ImmutableArtifactStore(tmp_path / "store")
    rid = uuid4()
    path, sha = store.put_revision_source("tenant_a", rid, b"%PDF-1.7 sample")

    path.write_bytes(b"%PDF-1.7 tampered!")
    with pytest.raises(ArtifactIntegrityError):
        store.read_revision_source("tenant_a", rid, sha)

    with pytest.raises(FileSecurityError):
        store.put_revision_source("../escape", rid, b"%PDF-1.7 x")


def test_dev_tokens_are_disabled_when_local_dev_is_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCFLOW_LOCAL_DEV", "0")
    monkeypatch.delenv("DOCFLOW_TOKENS_FILE", raising=False)
    assert load_tokens_from_env(DEFAULT_DEV_TOKENS) == {}


async def test_api_cross_tenant_acl_classification_and_hard_delete(tmp_path: Path) -> None:
    pkg_svc = SourcePackageService(storage_dir=tmp_path / "pkg")
    app = create_app(token_registry=DEFAULT_DEV_TOKENS, package_service=pkg_svc)
    transport = httpx.ASGITransport(app=app)

    headers_a_admin = {"Authorization": "Bearer dev-tenant-a-admin"}
    headers_a_reader = {"Authorization": "Bearer dev-tenant-a-reader"}
    headers_b_admin = {"Authorization": "Bearer dev-tenant-b-admin"}

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        r_unauth = await client.get("/v1/sources")
        assert r_unauth.status_code == 401

        # Upload confidential source in tenant_a
        up = await client.post(
            "/v1/sources",
            headers=headers_a_admin,
            files={"file": ("secret.pdf", _make_clean_pdf("CONFIDENTIAL SPEC"), "application/pdf")},
            data={"classification": "confidential", "metadata_json": "{}"},
        )
        assert up.status_code == 201
        source_id = up.json()["source_id"]

        # Reader role in same tenant lacks confidential clearance -> 403
        r_reader = await client.get(f"/v1/sources/{source_id}", headers=headers_a_reader)
        assert r_reader.status_code == 403

        # Tenant B admin cannot see Tenant A source -> 404
        r_cross = await client.get(f"/v1/sources/{source_id}", headers=headers_b_admin)
        assert r_cross.status_code == 404

        # Delete source -> 204 and immediate revocation
        r_del = await client.delete(f"/v1/sources/{source_id}", headers=headers_a_admin)
        assert r_del.status_code == 204
        r_gone = await client.get(f"/v1/sources/{source_id}", headers=headers_a_admin)
        assert r_gone.status_code == 404
