"""Layout-aware hierarchical chunker preserving headings, atomic table cells, bboxes, and identifiers."""
from __future__ import annotations

import re
from uuid import UUID

from docflow.core.canonical import (
    canonical_digest,
    extract_identifiers,
    normalize_unicode_punctuation,
    sha256_bytes,
)
from docflow.domain.models import BoundingBox, EvidenceElement

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])\s+|\n+")


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_unicode_punctuation(text or "")).strip()


def merge_bboxes(boxes: list[BoundingBox | None]) -> BoundingBox | None:
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    first = valid[0]
    if any(b.coordinate_system != first.coordinate_system for b in valid):
        return first
    return BoundingBox(
        x0=min(b.x0 for b in valid),
        y0=min(b.y0 for b in valid),
        x1=max(b.x1 for b in valid),
        y1=max(b.y1 for b in valid),
        page_width=first.page_width,
        page_height=first.page_height,
        coordinate_system=first.coordinate_system,
    )


class LayoutAwareChunker:
    """Normalizes and chunks layout elements while preserving section hierarchy and atomic table cells."""

    def __init__(
        self,
        *,
        max_chars: int = 750,
        min_merge_chars: int = 140,
        overlap_chars: int = 90,
    ):
        if max_chars < 150 or overlap_chars < 0 or overlap_chars >= max_chars:
            raise ValueError("Geçersiz LayoutAwareChunker parametreleri.")
        self.max_chars = max_chars
        self.min_merge_chars = min_merge_chars
        self.overlap_chars = overlap_chars
        self.config_hash = canonical_digest(
            {
                "chunker": "layout-aware-v2",
                "max_chars": max_chars,
                "min_merge_chars": min_merge_chars,
                "overlap_chars": overlap_chars,
            }
        )

    def split_long_text(self, text: str) -> list[str]:
        clean = _norm_ws(text)
        if len(clean) <= self.max_chars:
            return [clean] if clean else []

        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(clean) if s.strip()]
        chunks: list[str] = []
        buf = ""

        for sent in sentences:
            if len(sent) > self.max_chars:
                if buf:
                    chunks.append(buf)
                    buf = ""
                # Word-level fallback for unusually long single sentences
                start = 0
                step = self.max_chars - self.overlap_chars
                while start < len(sent):
                    end = min(len(sent), start + self.max_chars)
                    if end < len(sent):
                        ws = sent.rfind(" ", start + step // 2, end)
                        if ws > start:
                            end = ws
                    piece = sent[start:end].strip()
                    if piece:
                        chunks.append(piece)
                    if end >= len(sent):
                        break
                    start = max(start + 1, end - self.overlap_chars)
                continue

            candidate = f"{buf} {sent}".strip() if buf else sent
            if len(candidate) <= self.max_chars:
                buf = candidate
            else:
                if buf:
                    chunks.append(buf)
                    # Carry trailing overlap into next buffer
                    tail = buf[-self.overlap_chars :].lstrip()
                    ws_idx = tail.find(" ")
                    if 0 <= ws_idx < len(tail) - 1:
                        tail = tail[ws_idx + 1 :]
                    buf = f"{tail} {sent}".strip() if len(tail) + 1 + len(sent) <= self.max_chars else sent
                else:
                    buf = sent

        if buf:
            chunks.append(buf)
        return chunks

    def refine_elements(self, elements: list[EvidenceElement]) -> list[EvidenceElement]:
        """Merge tiny adjacent prose items in the same page/section and split oversized prose blocks."""
        refined: list[EvidenceElement] = []
        prose_buffer: list[EvidenceElement] = []

        def _flush_buffer() -> None:
            if not prose_buffer:
                return
            if len(prose_buffer) == 1 and len(prose_buffer[0].raw_text) <= self.max_chars:
                el = prose_buffer[0]
                refined.append(el.model_copy(update={"config_hash": self.config_hash}))
                prose_buffer.clear()
                return

            first = prose_buffer[0]
            joined_raw = "\n".join(b.raw_text.strip() for b in prose_buffer if b.raw_text.strip())
            merged_box = merge_bboxes([b.bbox for b in prose_buffer])
            merged_flags = sorted({fl for b in prose_buffer for fl in b.quality_flags})
            pieces = self.split_long_text(joined_raw)
            for idx, piece in enumerate(pieces):
                breadcrumb = " / ".join(first.section_path)
                contextual = f"{breadcrumb} — {piece}" if breadcrumb else piece
                id_raw, id_exact = extract_identifiers(contextual)
                refined.append(
                    EvidenceElement(
                        tenant_id=first.tenant_id,
                        family_id=first.family_id,
                        revision_id=first.revision_id,
                        ingestion_run_id=first.ingestion_run_id,
                        page_number=first.page_number,
                        bbox=merged_box,
                        section_path=list(first.section_path),
                        element_type=first.element_type,
                        raw_text=piece,
                        normalized_text=contextual,
                        identifiers_raw=id_raw,
                        identifiers_exact=id_exact,
                        source_hash=sha256_bytes(
                            f"{first.revision_id}:p{first.page_number}:chunk{len(refined)}_{idx}:{piece}".encode(
                                "utf-8"
                            )
                        ),
                        parser_name=first.parser_name,
                        parser_version=first.parser_version,
                        config_hash=self.config_hash,
                        confidence=min((b.confidence or 1.0) for b in prose_buffer),
                        quality_flags=merged_flags,
                    )
                )
            prose_buffer.clear()

        for el in elements:
            if el.element_type in ("table_cell", "table", "heading", "vlm_description") or "needs_review" in el.quality_flags:
                _flush_buffer()
                refined.append(el.model_copy(update={"config_hash": self.config_hash}))
                continue

            # Prose element (`paragraph` or `list_item`)
            if prose_buffer:
                prev = prose_buffer[-1]
                cur_len = sum(len(x.raw_text) for x in prose_buffer)
                same_group = (
                    prev.page_number == el.page_number
                    and prev.section_path == el.section_path
                    and prev.element_type == el.element_type
                )
                if same_group and cur_len < self.min_merge_chars and (cur_len + len(el.raw_text) <= self.max_chars):
                    prose_buffer.append(el)
                    continue
                _flush_buffer()

            prose_buffer.append(el)

        _flush_buffer()
        return refined
