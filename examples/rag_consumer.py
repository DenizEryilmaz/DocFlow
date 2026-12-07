"""Reference HTTP-only RAG consumer implementing the DocFlow_plan.md consumer contract.

Demonstrates how any external RAG application or AgentFlow consumes DocFlow packages
strictly over HTTP without sharing DocFlow's database, embedding model, or Qdrant:
1. Upload a PDF/PNG/JPEG via `POST /v1/sources` with `Idempotency-Key`.
2. Trigger & poll `POST /v1/sources/{source_id}/processing-jobs` via `Location`.
3. Download `manifest.json`, `elements.jsonl`, `chunks.jsonl`, verify SHA-256 digests.
4. Route `needs_review` packages to review queue; index `ready` packages idempotently
   by `(source_id, package_id, chunk_id)` with atomic active-package pointer swap.
5. Sync deletions across paginated `GET /v1/sources` and open original page previews
   via `GET /v1/sources/{source_id}/pages/{page_number}/preview`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import httpx

import re

_TOK_RE = re.compile(r"[a-z0-9çğıöşü]+(?:[-.:/][a-z0-9çğıöşü]+)*")


def _tokenize_simple(text: str) -> list[str]:
    low = (text or "").replace("İ", "i").replace("I", "ı").lower()
    return [t for t in _TOK_RE.findall(low) if len(t) >= 2]


@dataclass
class ConsumerChunkRecord:
    source_id: str
    package_id: str
    chunk_id: str
    page_numbers: list[int]
    section_path: list[str]
    element_ids: list[str]
    text: str


@dataclass
class ConsumerIndex:
    """Minimal consumer-owned search index keyed by active package per source_id."""

    active_package_by_source: dict[str, str] = field(default_factory=dict)
    chunks_by_source: dict[str, dict[str, ConsumerChunkRecord]] = field(default_factory=dict)
    review_queue_packages: list[str] = field(default_factory=list)
    ingest_count: int = 0

    def ingest_package(
        self,
        manifest: dict[str, Any],
        chunks: list[dict[str, Any]],
        *,
        allow_needs_review: bool = False,
    ) -> bool:
        """Idempotently ingest a verified package with atomic active-package swap."""
        source_id = str(manifest["source_id"])
        package_id = str(manifest["package_id"])
        quality = str(manifest["quality_status"])

        if quality == "needs_review" and not allow_needs_review:
            if package_id not in self.review_queue_packages:
                self.review_queue_packages.append(package_id)
            return False

        # Idempotency: if this exact package is already active for source_id, do not re-index
        if self.active_package_by_source.get(source_id) == package_id:
            return False

        # Prepare new chunks first, then swap active pointer atomically
        staged: dict[str, ConsumerChunkRecord] = {}
        for ch in chunks:
            cid = str(ch["chunk_id"])
            staged[cid] = ConsumerChunkRecord(
                source_id=source_id,
                package_id=package_id,
                chunk_id=cid,
                page_numbers=[int(p) for p in ch["page_numbers"]],
                section_path=list(ch.get("section_path") or []),
                element_ids=[str(e) for e in ch["element_ids"]],
                text=str(ch["text"]),
            )
        self.chunks_by_source[source_id] = staged
        self.active_package_by_source[source_id] = package_id
        self.ingest_count += 1
        return True

    def sync_deleted_sources(self, active_source_ids: set[str]) -> list[str]:
        removed = [sid for sid in list(self.active_package_by_source.keys()) if sid not in active_source_ids]
        for sid in removed:
            self.active_package_by_source.pop(sid, None)
            self.chunks_by_source.pop(sid, None)
        return removed

    def search(self, query: str, top_k: int = 5) -> list[tuple[ConsumerChunkRecord, float]]:
        q_toks = set(_tokenize_simple(query))
        if not q_toks:
            return []
        scored: list[tuple[ConsumerChunkRecord, float]] = []
        for chunk_map in self.chunks_by_source.values():
            for rec in chunk_map.values():
                c_toks = set(_tokenize_simple(rec.text))
                overlap = len(q_toks & c_toks)
                if overlap > 0:
                    scored.append((rec, overlap / len(q_toks)))
        scored.sort(key=lambda pair: (-pair[1], pair[0].chunk_id))
        return scored[:top_k]


class DocFlowHttpRagConsumer:
    """Pure HTTP client for DocFlow's `/v1/sources`, `/v1/processing-jobs`, and `/v1/packages` API."""

    def __init__(self, client: httpx.Client, token: str) -> None:
        self.client = client
        self.headers = {"Authorization": f"Bearer {token}"}
        self.index = ConsumerIndex()

    def upload_source(
        self,
        *,
        filename: str,
        content: bytes,
        mime_type: str = "application/pdf",
        classification: str = "internal",
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        hdrs = dict(self.headers)
        if idempotency_key:
            hdrs["Idempotency-Key"] = idempotency_key
        resp = self.client.post(
            "/v1/sources",
            headers=hdrs,
            files={"file": (filename, content, mime_type)},
            data={
                "classification": classification,
                "metadata_json": json.dumps(metadata or {}),
            },
        )
        resp.raise_for_status()
        return resp.json()

    def trigger_and_wait_job(
        self,
        source_id: str,
        *,
        profile: str = "fast",
        force_reprocess: bool = False,
        idempotency_key: str | None = None,
        max_polls: int = 40,
        poll_interval_sec: float = 0.05,
    ) -> dict[str, Any]:
        hdrs = dict(self.headers)
        if idempotency_key:
            hdrs["Idempotency-Key"] = idempotency_key
        resp = self.client.post(
            f"/v1/sources/{source_id}/processing-jobs",
            headers=hdrs,
            json={"profile": profile, "force_reprocess": force_reprocess},
        )
        resp.raise_for_status()
        location = resp.headers["Location"]

        job = resp.json()
        for _ in range(max_polls):
            poll = self.client.get(location, headers=self.headers)
            poll.raise_for_status()
            job = poll.json()
            if job["status"] in ("succeeded", "failed", "cancelled"):
                return job
            time.sleep(poll_interval_sec)
        return job

    def fetch_and_verify_package(self, package_id: str) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        m_resp = self.client.get(f"/v1/packages/{package_id}", headers=self.headers)
        m_resp.raise_for_status()
        manifest = m_resp.json()

        files_by_name = {f["filename"]: f for f in manifest["files"]}
        elements: list[dict[str, Any]] = []
        chunks: list[dict[str, Any]] = []

        for fname, target in (("elements.jsonl", elements), ("chunks.jsonl", chunks)):
            fentry = files_by_name[fname]
            f_resp = self.client.get(fentry["url"], headers=self.headers)
            f_resp.raise_for_status()
            raw = f_resp.content
            actual_sha = hashlib.sha256(raw).hexdigest()
            if actual_sha != fentry["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {fname}: expected {fentry['sha256']}, got {actual_sha}")
            for line in raw.decode("utf-8").splitlines():
                if line.strip():
                    target.append(json.loads(line))
            if len(target) != int(fentry["record_count"]):
                raise ValueError(f"Record count mismatch for {fname}")

        # Verify every chunk references valid element_ids in this package
        valid_el_ids = {str(e["element_id"]) for e in elements}
        for ch in chunks:
            for eid in ch["element_ids"]:
                if str(eid) not in valid_el_ids:
                    raise ValueError(f"Chunk {ch['chunk_id']} references missing element {eid}")
        return manifest, elements, chunks

    def sync_all_sources(self, *, page_size: int = 50) -> list[str]:
        active_ids: set[str] = set()
        offset = 0
        while True:
            resp = self.client.get(
                f"/v1/sources?limit={page_size}&offset={offset}",
                headers=self.headers,
            )
            resp.raise_for_status()
            page = resp.json()
            for item in page["items"]:
                active_ids.add(str(item["source_id"]))
            if not page["has_more"]:
                break
            offset += page_size
        return self.index.sync_deleted_sources(active_ids)

    def fetch_page_preview_png(self, source_id: str, page_number: int) -> bytes:
        resp = self.client.get(
            f"/v1/sources/{source_id}/pages/{page_number}/preview",
            headers=self.headers,
        )
        resp.raise_for_status()
        return resp.content
