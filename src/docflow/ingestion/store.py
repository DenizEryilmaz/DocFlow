"""Immutable, tenant-scoped, SHA-256 verified filesystem artifact store with atomic commits & purge."""
from __future__ import annotations

import os
import re
import secrets
import shutil
from pathlib import Path
from uuid import UUID

from docflow.core.canonical import sha256_bytes, sha256_file
from docflow.security.upload_guard import FileSecurityError, assert_not_symlink

_TENANT_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class ArtifactIntegrityError(RuntimeError):
    """Raised when stored artifact bytes do not match their expected SHA-256 digest."""


class ImmutableArtifactStore:
    """Stores source documents, rendered page previews, and run manifests atomically under a root dir."""

    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        assert_not_symlink(self.root)

    def _safe_join(self, *parts: str) -> Path:
        candidate = self.root.joinpath(*parts).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise FileSecurityError("PATH_TRAVERSAL", "Depolama kökü dışına erişim engellendi.") from exc
        # Ensure no intermediate symlink
        cur = self.root
        for part in parts:
            cur = cur / part
            if cur.exists():
                assert_not_symlink(cur)
        return candidate

    def _validate_tenant(self, tenant_id: str) -> str:
        if not _TENANT_RE.match(tenant_id):
            raise FileSecurityError("INVALID_TENANT", "Geçersiz kiracı kimliği.")
        return tenant_id

    def put_revision_source(self, tenant_id: str, revision_id: UUID, data: bytes, expected_sha256: str | None = None) -> tuple[Path, str]:
        """Atomically persist immutable source bytes for a revision and verify SHA-256."""
        t = self._validate_tenant(tenant_id)
        actual_sha = sha256_bytes(data)
        if expected_sha256 is not None:
            if not _SHA_RE.match(expected_sha256) or actual_sha != expected_sha256:
                raise ArtifactIntegrityError(
                    f"SHA-256 uyuşmazlığı: beklenen={expected_sha256}, hesaplanan={actual_sha}"
                )

        rev_dir = self._safe_join(t, "revisions", str(revision_id))
        rev_dir.mkdir(parents=True, exist_ok=True)
        target = rev_dir / f"source_{actual_sha}.bin"
        if target.exists():
            if sha256_file(target) != actual_sha:
                raise ArtifactIntegrityError("Mevcut kaynak dosyası bozulmuş.")
            return target, actual_sha

        tmp = rev_dir / f".tmp_{secrets.token_hex(8)}"
        try:
            with tmp.open("wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

        if sha256_file(target) != actual_sha:
            target.unlink(missing_ok=True)
            raise ArtifactIntegrityError("Atomik yazma sonrası SHA-256 doğrulaması başarısız.")
        return target, actual_sha

    def read_revision_source(self, tenant_id: str, revision_id: UUID, expected_sha256: str) -> bytes:
        t = self._validate_tenant(tenant_id)
        if not _SHA_RE.match(expected_sha256):
            raise ArtifactIntegrityError("Geçersiz SHA-256 formatı.")
        target = self._safe_join(t, "revisions", str(revision_id), f"source_{expected_sha256}.bin")
        if not target.is_file():
            raise FileNotFoundError(f"Kaynak dosya bulunamadı: revision={revision_id}")
        data = target.read_bytes()
        if sha256_bytes(data) != expected_sha256:
            raise ArtifactIntegrityError("Kaynak dosya bütünlük doğrulamasından geçemedi.")
        return data

    def put_page_preview(self, tenant_id: str, revision_id: UUID, page_number: int, png_bytes: bytes) -> Path:
        if page_number < 1:
            raise ValueError("Sayfa numarası >= 1 olmalıdır.")
        t = self._validate_tenant(tenant_id)
        pages_dir = self._safe_join(t, "revisions", str(revision_id), "pages")
        pages_dir.mkdir(parents=True, exist_ok=True)
        target = pages_dir / f"page_{page_number:04d}.png"
        tmp = pages_dir / f".tmp_page_{page_number}_{secrets.token_hex(6)}"
        try:
            with tmp.open("wb") as f:
                f.write(png_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
        return target

    def read_page_preview(self, tenant_id: str, revision_id: UUID, page_number: int) -> bytes | None:
        t = self._validate_tenant(tenant_id)
        target = self._safe_join(t, "revisions", str(revision_id), "pages", f"page_{page_number:04d}.png")
        if not target.is_file():
            return None
        return target.read_bytes()

    def purge_revision(self, tenant_id: str, revision_id: UUID) -> bool:
        """Hard-delete all source and preview files for a revision."""
        t = self._validate_tenant(tenant_id)
        rev_dir = self._safe_join(t, "revisions", str(revision_id))
        if rev_dir.exists():
            shutil.rmtree(rev_dir)
            return True
        return False

    def purge_family(self, tenant_id: str, revision_ids: list[UUID]) -> int:
        removed = 0
        for rid in revision_ids:
            if self.purge_revision(tenant_id, rid):
                removed += 1
        return removed
