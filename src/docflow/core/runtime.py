"""Shared runtime factory for DocFlow's pure document-preparation & packaging service (zero RAG dependency)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Any

from docflow.domain.models import Principal
from docflow.ingestion.store import ImmutableArtifactStore
from docflow.packaging.service import SourcePackageService
from docflow.parsing.pdf_backend import BaselineDocumentParser


@dataclass
class RuntimeBundle:
    package_service: SourcePackageService
    pg_pool: Any | None = None

    async def close(self) -> None:
        if self.pg_pool is not None:
            await self.pg_pool.close()


def build_parser_from_env() -> Any:
    mode = os.getenv("DOCFLOW_PARSER_MODE", "baseline").strip().lower()
    if mode == "adaptive":
        from docflow.parsing.docling_adapter import AdaptiveDocumentParser

        return AdaptiveDocumentParser()
    if mode == "docling":
        from docflow.parsing.docling_adapter import DoclingLayoutOCRAdapter

        return DoclingLayoutOCRAdapter()
    return BaselineDocumentParser()


async def build_runtime_from_env() -> RuntimeBundle:
    storage_dir = Path(os.getenv("DOCFLOW_PACKAGES_DIR", "./.local/docflow_packages"))
    artifact_dir = Path(os.getenv("DOCFLOW_ARTIFACT_ROOT", str(storage_dir / "blobs")))
    store = ImmutableArtifactStore(artifact_dir)
    package_service = SourcePackageService(
        storage_dir=storage_dir,
        artifact_store=store,
    )
    return RuntimeBundle(package_service=package_service, pg_pool=None)


def load_tokens_from_env(default_dev_tokens: dict[str, Principal]) -> dict[str, Principal]:
    """Load bearer tokens safely: dev tokens are ONLY active when DOCFLOW_LOCAL_DEV == '1'."""
    tokens_file = os.getenv("DOCFLOW_TOKENS_FILE", "").strip()
    if tokens_file:
        raw = json.loads(Path(tokens_file).read_text(encoding="utf-8"))
        return {tok: Principal(**spec) for tok, spec in raw.items()}

    if os.getenv("DOCFLOW_LOCAL_DEV") == "1":
        return dict(default_dev_tokens)

    return {}
