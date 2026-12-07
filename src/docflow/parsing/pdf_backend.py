"""PDF & image preflight, native/table extraction, optional OCR hook, and page preview rendering."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from typing import Callable
from uuid import UUID

import fitz  # PyMuPDF (isolated in this backend module per docs/licenses.md)
from PIL import Image

from docflow.core.canonical import (
    canonical_digest,
    extract_identifiers,
    normalize_unicode_punctuation,
    sha256_bytes,
)
from docflow.domain.models import BoundingBox, ElementType, EvidenceElement, TableCellData
from docflow.parsing.table_cells import parse_cell_number, row_label_width

PARSER_NAME = "pymupdf-baseline"
PARSER_VERSION = "1.26.7"


@dataclass(frozen=True)
class PageProfile:
    page_number: int
    width: float
    height: float
    char_count: int
    replacement_char_ratio: float
    image_area_ratio: float
    vector_drawing_count: int
    detected_table_count: int
    needs_ocr: bool
    recommended_tier: str  # "native_fast" | "layout_ocr"


OcrPageFn = Callable[[Image.Image, int], list[str]]


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", normalize_unicode_punctuation(text or "")).strip()


def _is_heading_line(text: str, max_font_size: float, body_font_size: float) -> bool:
    clean = text.strip()
    if not clean or len(clean) > 120:
        return False
    if max_font_size >= body_font_size + 1.5:
        return True
    if re.match(r"^(?:\d+(?:\.\d+){0,3}|BÖLÜM\s+\d+|SECTION\s+\d+)\s+[A-ZÇĞİÖŞÜ]", clean):
        return True
    return False


class BaselineDocumentParser:
    """Deterministic M0/M1 parser extracting page profiles, paragraphs, headings, and structured table cells."""

    def __init__(
        self,
        *,
        ocr_fn: OcrPageFn | None = None,
        max_chunk_chars: int = 700,
        chunk_overlap_chars: int = 100,
    ):
        if max_chunk_chars < 120 or chunk_overlap_chars < 0 or chunk_overlap_chars >= max_chunk_chars:
            raise ValueError("Geçersiz parçalama (chunking) parametreleri.")
        self.ocr_fn = ocr_fn
        self.max_chunk_chars = max_chunk_chars
        self.chunk_overlap_chars = chunk_overlap_chars
        self.config_hash = canonical_digest(
            {
                "parser": PARSER_NAME,
                "version": PARSER_VERSION,
                "table_schema": 2,
                "ocr_enabled": ocr_fn is not None,
                "max_chunk_chars": max_chunk_chars,
                "chunk_overlap_chars": chunk_overlap_chars,
            }
        )

    def _split_chunks(self, text: str) -> list[str]:
        if len(text) <= self.max_chunk_chars:
            return [text]
        chunks: list[str] = []
        start = 0
        n = len(text)
        step = self.max_chunk_chars - self.chunk_overlap_chars
        while start < n:
            end = min(n, start + self.max_chunk_chars)
            if end < n:
                ws = text.rfind(" ", start + step // 2, end)
                if ws > start:
                    end = ws
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            if end >= n:
                break
            start = max(start + 1, end - self.chunk_overlap_chars)
        return chunks or [text]

    def preflight_pdf(self, data: bytes) -> list[PageProfile]:
        profiles: list[PageProfile] = []
        with fitz.open(stream=data, filetype="pdf") as doc:
            for idx, page in enumerate(doc):
                rect = page.rect
                page_area = max(1.0, float(rect.width * rect.height))
                raw_text = page.get_text("text") or ""
                non_ws = [ch for ch in raw_text if not ch.isspace()]
                char_count = len(non_ws)
                repl_count = sum(1 for ch in non_ws if ch == "\ufffd")
                repl_ratio = (repl_count / char_count) if char_count > 0 else 0.0

                img_area = 0.0
                for img_info in page.get_image_info(hashes=False):
                    b = img_info.get("bbox")
                    if b and len(b) == 4:
                        w = max(0.0, float(b[2] - b[0]))
                        h = max(0.0, float(b[3] - b[1]))
                        img_area += min(page_area, w * h)
                img_ratio = min(1.0, img_area / page_area)

                drawings = len(page.get_drawings())
                tabs = page.find_tables()
                table_count = len(tabs.tables) if tabs else 0

                needs_ocr = (char_count < 25 and img_ratio >= 0.25) or repl_ratio > 0.05
                tier = "layout_ocr" if (needs_ocr or table_count > 0 or img_ratio > 0.5) else "native_fast"

                profiles.append(
                    PageProfile(
                        page_number=idx + 1,
                        width=float(rect.width),
                        height=float(rect.height),
                        char_count=char_count,
                        replacement_char_ratio=round(repl_ratio, 4),
                        image_area_ratio=round(img_ratio, 4),
                        vector_drawing_count=drawings,
                        detected_table_count=table_count,
                        needs_ocr=needs_ocr,
                        recommended_tier=tier,
                    )
                )
        return profiles

    def parse_document(
        self,
        *,
        data: bytes,
        mime_type: str,
        tenant_id: str,
        family_id: UUID,
        revision_id: UUID,
        ingestion_run_id: UUID,
    ) -> tuple[list[EvidenceElement], list[PageProfile]]:
        if mime_type in ("image/png", "image/jpeg"):
            return self._parse_image_document(
                data=data,
                tenant_id=tenant_id,
                family_id=family_id,
                revision_id=revision_id,
                ingestion_run_id=ingestion_run_id,
            )

        profiles = self.preflight_pdf(data)
        elements: list[EvidenceElement] = []
        current_section: list[str] = []

        with fitz.open(stream=data, filetype="pdf") as doc:
            for idx, page in enumerate(doc):
                page_no = idx + 1
                prof = profiles[idx]
                pw, ph = float(page.rect.width), float(page.rect.height)

                # Pre-scan page text blocks to compute median body font and vertical y0 heading positions
                page_dict = page.get_text("dict")
                blocks = page_dict.get("blocks", [])
                font_sizes: list[float] = []
                for b in blocks:
                    if b.get("type") == 0:
                        for line in b.get("lines", []):
                            for span in line.get("spans", []):
                                if span.get("text", "").strip():
                                    font_sizes.append(float(span.get("size", 10.0)))
                body_font = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else 10.0

                page_headings: list[tuple[float, str]] = []
                for b in blocks:
                    if b.get("type") != 0:
                        continue
                    b_rect = fitz.Rect(b["bbox"])
                    max_sz = 0.0
                    l_texts: list[str] = []
                    for line in b.get("lines", []):
                        st = "".join(sp.get("text", "") for sp in line.get("spans", []))
                        for sp in line.get("spans", []):
                            max_sz = max(max_sz, float(sp.get("size", 0.0)))
                        if st.strip():
                            l_texts.append(st.strip())
                    bn = _normalize_whitespace("\n".join(l_texts))
                    if bn and _is_heading_line(bn, max_sz, body_font):
                        page_headings.append((float(b_rect.y0), bn))
                page_headings.sort(key=lambda h: h[0])

                def _section_at_y(y_pos: float) -> list[str]:
                    preceding = [hdr for hy, hdr in page_headings if hy <= y_pos]
                    if preceding:
                        return [preceding[-1]]
                    return list(current_section)

                # 1. Extract structured tables first and track their bounding rectangles to avoid duplicate text blocks
                table_rects: list[fitz.Rect] = []
                tabs = page.find_tables()
                if tabs and tabs.tables:
                    for t_idx, table in enumerate(tabs.tables):
                        t_bbox = fitz.Rect(table.bbox)
                        table_rects.append(t_bbox)
                        table_section = _section_at_y(float(t_bbox.y0))
                        rows = table.extract() or []
                        cleaned_rows = [
                            (index, [_normalize_whitespace(cell or "") for cell in row])
                            for index, row in enumerate(rows)
                            if any(_normalize_whitespace(c or "") for c in row)
                        ]
                        if not cleaned_rows:
                            continue
                        table_id = f"p{page_no}_t{t_idx + 1}"
                        col_headers = cleaned_rows[0][1] if len(cleaned_rows) >= 2 else []
                        label_width = row_label_width(col_headers)

                        # Emit whole-table summary element
                        md_lines = [" | ".join(row) for _, row in cleaned_rows]
                        table_raw = "\n".join(md_lines)
                        id_raw, id_exact = extract_identifiers(table_raw)
                        elements.append(
                            EvidenceElement(
                                tenant_id=tenant_id,
                                family_id=family_id,
                                revision_id=revision_id,
                                ingestion_run_id=ingestion_run_id,
                                page_number=page_no,
                                bbox=BoundingBox(
                                    x0=max(0.0, float(t_bbox.x0)),
                                    y0=max(0.0, float(t_bbox.y0)),
                                    x1=max(0.0, float(t_bbox.x1)),
                                    y1=max(0.0, float(t_bbox.y1)),
                                    page_width=pw,
                                    page_height=ph,
                                ),
                                section_path=list(table_section),
                                element_type="table",
                                raw_text=table_raw,
                                normalized_text=_normalize_whitespace(table_raw),
                                identifiers_raw=id_raw,
                                identifiers_exact=id_exact,
                                source_hash=sha256_bytes(
                                    f"{revision_id}:{page_no}:{table_id}:{table_raw}".encode("utf-8")
                                ),
                                parser_name=PARSER_NAME,
                                parser_version=PARSER_VERSION,
                                config_hash=self.config_hash,
                                confidence=0.95,
                                quality_flags=[],
                            )
                        )

                        # Emit cell-level structured evidence for data rows
                        data_rows = cleaned_rows[1:] if len(cleaned_rows) >= 2 else cleaned_rows
                        condition_col_indices = {
                            c_j
                            for c_j, hdr in enumerate(col_headers)
                            if any(
                                k in hdr.lower()
                                for k in ("koşul", "kosul", "condition", "not", "note")
                            )
                        }
                        cell_locations = table.rows
                        for r_i, row in data_rows:
                            row_hdr = list(dict.fromkeys(filter(None, row[:label_width]))) if len(row) > 1 else []
                            condition_val: str | None = None
                            for c_j in sorted(condition_col_indices):
                                if c_j < len(row) and row[c_j]:
                                    condition_val = row[c_j]
                                    break

                            for c_i, cell_val in enumerate(row):
                                if not cell_val:
                                    continue
                                if c_i < label_width and len(row) > label_width:
                                    continue
                                if c_i in condition_col_indices and len(row) > len(condition_col_indices) + 1:
                                    continue
                                col_hdr = [col_headers[c_i]] if c_i < len(col_headers) and col_headers[c_i] else []
                                num_v, unit_v, canon_num, canon_u, cell_note = parse_cell_number(
                                    cell_val, col_hdr[0] if col_hdr else ""
                                )
                                condition = "; ".join(filter(None, (condition_val, cell_note))) or None
                                location = cell_locations[r_i].cells[c_i]
                                cell_bbox = None
                                if location is not None:
                                    cell_rect = fitz.Rect(location) * page.rotation_matrix
                                    cell_bbox = BoundingBox(
                                        x0=max(0.0, cell_rect.x0), y0=max(0.0, cell_rect.y0),
                                        x1=min(pw, cell_rect.x1), y1=min(ph, cell_rect.y1),
                                        page_width=pw, page_height=ph,
                                    )
                                synthesized = " — ".join(
                                    part
                                    for part in [
                                        " / ".join(table_section),
                                        " / ".join(row_hdr),
                                        " / ".join(col_hdr),
                                        cell_val,
                                        f"({condition_val})" if condition_val and cell_val != condition_val else "",
                                    ]
                                    if part
                                )
                                c_raw_ids, c_exact_ids = extract_identifiers(synthesized)
                                elements.append(
                                    EvidenceElement(
                                        tenant_id=tenant_id,
                                        family_id=family_id,
                                        revision_id=revision_id,
                                        ingestion_run_id=ingestion_run_id,
                                        page_number=page_no,
                                        bbox=cell_bbox,
                                        section_path=list(table_section),
                                        element_type="table_cell",
                                        raw_text=synthesized,
                                        normalized_text=_normalize_whitespace(synthesized),
                                        identifiers_raw=c_raw_ids,
                                        identifiers_exact=c_exact_ids,
                                        table_cell=TableCellData(
                                            table_id=table_id,
                                            row_index=r_i,
                                            col_index=c_i,
                                            row_headers=row_hdr,
                                            col_headers=col_hdr,
                                            raw_value=cell_val,
                                            numeric_value=num_v,
                                            unit=unit_v,
                                            canonical_numeric_value=canon_num,
                                            canonical_unit=canon_u,
                                            condition=condition,
                                        ),
                                        source_hash=sha256_bytes(
                                            f"{revision_id}:{page_no}:{table_id}:r{r_i}:c{c_i}:{synthesized}".encode(
                                                "utf-8"
                                            )
                                        ),
                                        parser_name=PARSER_NAME,
                                        parser_version=PARSER_VERSION,
                                        config_hash=self.config_hash,
                                        confidence=0.95,
                                        quality_flags=[],
                                    )
                                )

                # 2. Extract text blocks outside table rectangles
                extracted_text_blocks = 0
                for b_idx, b in enumerate(blocks):
                    if b.get("type") != 0:
                        continue
                    b_rect = fitz.Rect(b["bbox"])
                    if any(
                        (b_rect & tr).get_area() / max(1.0, b_rect.get_area()) > 0.65
                        for tr in table_rects
                    ):
                        continue

                    lines_text: list[str] = []
                    max_sz = 0.0
                    for line in b.get("lines", []):
                        spans_txt = "".join(sp.get("text", "") for sp in line.get("spans", []))
                        for sp in line.get("spans", []):
                            max_sz = max(max_sz, float(sp.get("size", 0.0)))
                        if spans_txt.strip():
                            lines_text.append(spans_txt.strip())

                    block_raw = "\n".join(lines_text).strip()
                    block_norm = _normalize_whitespace(block_raw)
                    if not block_norm:
                        continue

                    extracted_text_blocks += 1
                    is_hdr = _is_heading_line(block_norm, max_sz, body_font)
                    el_type: ElementType = "heading" if is_hdr else "paragraph"
                    if is_hdr:
                        current_section = [block_norm]

                    chunks = [block_raw] if is_hdr else self._split_chunks(block_norm)
                    q_flags: list[str] = []
                    if "\ufffd" in block_raw:
                        q_flags.append("replacement_characters_present")

                    for ch_idx, chunk_raw in enumerate(chunks):
                        chunk_norm = _normalize_whitespace(chunk_raw)
                        contextual_norm = (
                            f"{' / '.join(current_section)} — {chunk_norm}"
                            if current_section and not is_hdr
                            else chunk_norm
                        )
                        id_raw, id_exact = extract_identifiers(contextual_norm)
                        elements.append(
                            EvidenceElement(
                                tenant_id=tenant_id,
                                family_id=family_id,
                                revision_id=revision_id,
                                ingestion_run_id=ingestion_run_id,
                                page_number=page_no,
                                bbox=BoundingBox(
                                    x0=max(0.0, float(b_rect.x0)),
                                    y0=max(0.0, float(b_rect.y0)),
                                    x1=max(0.0, float(b_rect.x1)),
                                    y1=max(0.0, float(b_rect.y1)),
                                    page_width=pw,
                                    page_height=ph,
                                ),
                                section_path=list(current_section),
                                element_type=el_type,
                                raw_text=chunk_raw if len(chunks) > 1 else block_raw,
                                normalized_text=contextual_norm,
                                identifiers_raw=id_raw,
                                identifiers_exact=id_exact,
                                source_hash=sha256_bytes(
                                    f"{revision_id}:{page_no}:b{b_idx}:c{ch_idx}:{chunk_raw}".encode("utf-8")
                                ),
                                parser_name=PARSER_NAME,
                                parser_version=PARSER_VERSION,
                                config_hash=self.config_hash,
                                confidence=0.98 if not q_flags else 0.60,
                                quality_flags=list(q_flags),
                            )
                        )

                # 3. Handle scanned / image-only pages honestly (never silently drop or fabricate)
                if prof.needs_ocr and extracted_text_blocks == 0 and not table_rects:
                    if self.ocr_fn is not None:
                        pix = page.get_pixmap(dpi=200)
                        pil_img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_lines = self.ocr_fn(pil_img, page_no)
                        joined = "\n".join(line.strip() for line in ocr_lines if line.strip())
                        if joined:
                            id_raw, id_exact = extract_identifiers(joined)
                            elements.append(
                                EvidenceElement(
                                    tenant_id=tenant_id,
                                    family_id=family_id,
                                    revision_id=revision_id,
                                    ingestion_run_id=ingestion_run_id,
                                    page_number=page_no,
                                    bbox=BoundingBox(
                                        x0=0.0,
                                        y0=0.0,
                                        x1=pw,
                                        y1=ph,
                                        page_width=pw,
                                        page_height=ph,
                                    ),
                                    section_path=list(current_section),
                                    element_type="paragraph",
                                    raw_text=joined,
                                    normalized_text=_normalize_whitespace(joined),
                                    identifiers_raw=id_raw,
                                    identifiers_exact=id_exact,
                                    source_hash=sha256_bytes(
                                        f"{revision_id}:{page_no}:ocr:{joined}".encode("utf-8")
                                    ),
                                    parser_name=f"{PARSER_NAME}+ocr",
                                    parser_version=PARSER_VERSION,
                                    config_hash=self.config_hash,
                                    confidence=0.75,
                                    quality_flags=["ocr_extracted"],
                                )
                            )
                            continue

                    # Fail-closed quality flag when OCR is unavailable or returned empty
                    marker = f"[SCANNED_PAGE_NEEDS_REVIEW page={page_no}]"
                    elements.append(
                        EvidenceElement(
                            tenant_id=tenant_id,
                            family_id=family_id,
                            revision_id=revision_id,
                            ingestion_run_id=ingestion_run_id,
                            page_number=page_no,
                            bbox=BoundingBox(
                                x0=0.0,
                                y0=0.0,
                                x1=pw,
                                y1=ph,
                                page_width=pw,
                                page_height=ph,
                            ),
                            section_path=list(current_section),
                            element_type="paragraph",
                            raw_text="",
                            normalized_text="",
                            identifiers_raw=[],
                            identifiers_exact=[],
                            source_hash=sha256_bytes(f"{revision_id}:{page_no}:{marker}".encode("utf-8")),
                            parser_name=PARSER_NAME,
                            parser_version=PARSER_VERSION,
                            config_hash=self.config_hash,
                            confidence=0.0,
                            quality_flags=["scanned_page_needs_ocr", "needs_review"],
                        )
                    )

        return elements, profiles

    def _parse_image_document(
        self,
        *,
        data: bytes,
        tenant_id: str,
        family_id: UUID,
        revision_id: UUID,
        ingestion_run_id: UUID,
    ) -> tuple[list[EvidenceElement], list[PageProfile]]:
        with Image.open(io.BytesIO(data)) as img:
            w, h = float(img.width), float(img.height)
            rgb = img.convert("RGB")

        prof = PageProfile(
            page_number=1,
            width=w,
            height=h,
            char_count=0,
            replacement_char_ratio=0.0,
            image_area_ratio=1.0,
            vector_drawing_count=0,
            detected_table_count=0,
            needs_ocr=True,
            recommended_tier="layout_ocr",
        )
        if self.ocr_fn is not None:
            lines = self.ocr_fn(rgb, 1)
            joined = "\n".join(line.strip() for line in lines if line.strip())
            if joined:
                id_raw, id_exact = extract_identifiers(joined)
                el = EvidenceElement(
                    tenant_id=tenant_id,
                    family_id=family_id,
                    revision_id=revision_id,
                    ingestion_run_id=ingestion_run_id,
                    page_number=1,
                    bbox=BoundingBox(
                        x0=0.0,
                        y0=0.0,
                        x1=w,
                        y1=h,
                        page_width=w,
                        page_height=h,
                        coordinate_system="pixels_top_left",
                    ),
                    section_path=[],
                    element_type="paragraph",
                    raw_text=joined,
                    normalized_text=_normalize_whitespace(joined),
                    identifiers_raw=id_raw,
                    identifiers_exact=id_exact,
                    source_hash=sha256_bytes(f"{revision_id}:img1:{joined}".encode("utf-8")),
                    parser_name=f"{PARSER_NAME}+ocr",
                    parser_version=PARSER_VERSION,
                    config_hash=self.config_hash,
                    confidence=0.75,
                    quality_flags=["ocr_extracted"],
                )
                return [el], [prof]

        el = EvidenceElement(
            tenant_id=tenant_id,
            family_id=family_id,
            revision_id=revision_id,
            ingestion_run_id=ingestion_run_id,
            page_number=1,
            bbox=BoundingBox(
                x0=0.0,
                y0=0.0,
                x1=w,
                y1=h,
                page_width=w,
                page_height=h,
                coordinate_system="pixels_top_left",
            ),
            section_path=[],
            element_type="paragraph",
            raw_text="",
            normalized_text="",
            identifiers_raw=[],
            identifiers_exact=[],
            source_hash=sha256_bytes(f"{revision_id}:img1:needs_review".encode("utf-8")),
            parser_name=PARSER_NAME,
            parser_version=PARSER_VERSION,
            config_hash=self.config_hash,
            confidence=0.0,
            quality_flags=["scanned_page_needs_ocr", "needs_review"],
        )
        return [el], [prof]


def render_page_png(data: bytes, mime_type: str, page_number: int, dpi: int = 140) -> bytes:
    """Render 1-based page from PDF or image source into PNG bytes."""
    if page_number < 1:
        raise ValueError("Sayfa numarası >= 1 olmalıdır.")
    if mime_type in ("image/png", "image/jpeg"):
        if page_number != 1:
            raise IndexError("Görüntü belgesi yalnızca 1 sayfa içerir.")
        with Image.open(io.BytesIO(data)) as img:
            out = io.BytesIO()
            img.convert("RGB").save(out, format="PNG")
            return out.getvalue()

    with fitz.open(stream=data, filetype="pdf") as doc:
        if page_number > len(doc):
            raise IndexError(f"Sayfa bulunamadı: {page_number} > {len(doc)}")
        pix = doc[page_number - 1].get_pixmap(dpi=dpi)
        return pix.tobytes("png")
