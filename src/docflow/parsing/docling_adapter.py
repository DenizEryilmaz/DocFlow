"""Docling layout/table/OCR adapter and page-level Adaptive Parser Router (M2)."""
from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import fitz
import numpy as np
from PIL import Image

from docflow.core.canonical import (
    canonical_digest,
    extract_identifiers,
    normalize_unicode_punctuation,
    sha256_bytes,
)
from docflow.domain.models import BoundingBox, ElementType, EvidenceElement, TableCellData
from docflow.parsing.chunker import LayoutAwareChunker
from docflow.parsing.pdf_backend import BaselineDocumentParser, PageProfile, _normalize_whitespace
from docflow.parsing.table_cells import parse_cell_number, row_label_width


class RapidOcrCallable:
    """Lightweight ONNX OCR callable usable standalone or for scanned image pages."""

    def __init__(self) -> None:
        self._engine: Any = None

    def _ensure_loaded(self) -> Any:
        if self._engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]

                self._engine = RapidOCR()
            except ImportError:
                from rapidocr import RapidOCR  # type: ignore[import-not-found]

                self._engine = RapidOCR()
        return self._engine

    def __call__(self, img: Image.Image, _page_no: int) -> list[str]:
        engine = self._ensure_loaded()
        arr = np.asarray(img.convert("RGB"))
        result = engine(arr)
        # rapidocr_onnxruntime returns (boxes_texts_scores, elapse); rapidocr v3 returns RapidOCROutput
        if isinstance(result, tuple):
            items = result[0]
            if not items:
                return []
            return [str(entry[1]).strip() for entry in items if len(entry) >= 2 and str(entry[1]).strip()]
        txts = getattr(result, "txts", None)
        if txts:
            return [str(t).strip() for t in txts if str(t).strip()]
        return []


def _docling_bbox_to_top_left(prov_bbox: Any, page_w: float, page_h: float) -> BoundingBox | None:
    if prov_bbox is None or page_w <= 0 or page_h <= 0:
        return None
    try:
        coord_origin = str(getattr(prov_bbox, "coord_origin", "TOPLEFT")).upper()
        l_val = float(prov_bbox.l)
        r_val = float(prov_bbox.r)
        t_val = float(prov_bbox.t)
        b_val = float(prov_bbox.b)
        if "BOTTOMLEFT" in coord_origin:
            y0 = max(0.0, page_h - max(t_val, b_val))
            y1 = max(y0, page_h - min(t_val, b_val))
        else:
            y0 = max(0.0, min(t_val, b_val))
            y1 = max(y0, max(t_val, b_val))
        x0 = max(0.0, min(l_val, r_val))
        x1 = max(x0, max(l_val, r_val))
        return BoundingBox(
            x0=round(x0, 2),
            y0=round(y0, 2),
            x1=round(min(page_w, x1), 2),
            y1=round(min(page_h, y1), 2),
            page_width=round(page_w, 2),
            page_height=round(page_h, 2),
            coordinate_system="pdf_points_top_left",
        )
    except Exception:
        return None


class DoclingLayoutOCRAdapter:
    """Structured PDF & Image parser backed by Docling (layout + TableFormer + OCR)."""

    parser_name = "docling-layout-ocr"

    def __init__(
        self,
        *,
        do_ocr: bool = True,
        do_table_structure: bool = True,
        chunker: LayoutAwareChunker | None = None,
    ):
        import importlib.metadata

        self.do_ocr = do_ocr
        self.do_table_structure = do_table_structure
        self.chunker = chunker or LayoutAwareChunker()
        self._converter: Any = None
        try:
            self._docling_version = importlib.metadata.version("docling")
        except Exception:
            self._docling_version = "2.x"
        self.config_hash = canonical_digest(
            {
                "parser": self.parser_name,
                "version": self._docling_version,
                "table_schema": 2,
                "do_ocr": do_ocr,
                "do_table_structure": do_table_structure,
                "chunker": self.chunker.config_hash,
            }
        )

    def _get_converter(self) -> Any:
        if self._converter is None:
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.document_converter import (
                DocumentConverter,
                ImageFormatOption,
                PdfFormatOption,
            )

            opts = PdfPipelineOptions()
            opts.do_ocr = self.do_ocr
            opts.do_table_structure = self.do_table_structure
            self._converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=opts),
                    InputFormat.IMAGE: ImageFormatOption(pipeline_options=opts),
                }
            )
        return self._converter

    def parse_document(
        self,
        *,
        data: bytes,
        mime_type: str,
        tenant_id: str,
        family_id: UUID,
        revision_id: UUID,
        ingestion_run_id: UUID,
        page_offset: int = 0,
    ) -> list[EvidenceElement]:
        suffix = ".pdf" if mime_type == "application/pdf" else (".png" if mime_type == "image/png" else ".jpg")
        page_count = 1
        if mime_type == "application/pdf":
            with fitz.open(stream=data, filetype="pdf") as pdf:
                page_count = pdf.page_count
        converter = self._get_converter()

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)

        try:
            conv_res = converter.convert(str(tmp_path))
            dl_doc = conv_res.document
        finally:
            tmp_path.unlink(missing_ok=True)

        # Page dimensions lookup
        page_dims: dict[int, tuple[float, float]] = {}
        for p_no, p_obj in getattr(dl_doc, "pages", {}).items():
            sz = getattr(p_obj, "size", None)
            if sz is not None:
                page_dims[int(p_no)] = (float(sz.width), float(sz.height))

        raw_elements: list[EvidenceElement] = []
        current_section: list[str] = []
        table_counter = 0

        for item, _level in dl_doc.iterate_items():
            label_str = str(getattr(item, "label", "")).lower()
            provs = getattr(item, "prov", None) or []
            local_page = int(provs[0].page_no) if provs else 1
            global_page = local_page + page_offset
            pw, ph = page_dims.get(local_page, (595.0, 842.0))
            bbox = _docling_bbox_to_top_left(provs[0].bbox, pw, ph) if provs else None

            # Handle TableItem
            if "table" in label_str and hasattr(item, "export_to_dataframe"):
                table_counter += 1
                table_id = f"dl_p{global_page}_t{table_counter}"
                try:
                    df = item.export_to_dataframe(doc=dl_doc)
                except TypeError:
                    df = item.export_to_dataframe()

                col_headers = [_normalize_whitespace(str(c)) for c in df.columns.tolist()]
                rows = [
                    [_normalize_whitespace(str(v)) for v in row]
                    for row in df.fillna("").values.tolist()
                ]
                if not any(any(row) for row in rows):
                    continue

                grid = item.data.grid
                first_body_row = len(grid) - len(rows)
                label_width = row_label_width(col_headers)
                header_line = " | ".join(col_headers)
                body_lines = [" | ".join(row) for row in rows if any(row)]
                table_raw = "\n".join([header_line] + body_lines if any(col_headers) else body_lines)
                id_raw, id_exact = extract_identifiers(table_raw)

                raw_elements.append(
                    EvidenceElement(
                        tenant_id=tenant_id,
                        family_id=family_id,
                        revision_id=revision_id,
                        ingestion_run_id=ingestion_run_id,
                        page_number=global_page,
                        bbox=bbox,
                        section_path=list(current_section),
                        element_type="table",
                        raw_text=table_raw,
                        normalized_text=_normalize_whitespace(table_raw),
                        identifiers_raw=id_raw,
                        identifiers_exact=id_exact,
                        source_hash=sha256_bytes(
                            f"{revision_id}:{global_page}:{table_id}:{table_raw}".encode("utf-8")
                        ),
                        parser_name=self.parser_name,
                        parser_version=self._docling_version,
                        config_hash=self.config_hash,
                        confidence=0.96,
                        quality_flags=["docling_table"],
                    )
                )

                condition_cols = {
                    c_j
                    for c_j, hdr in enumerate(col_headers)
                    if any(k in hdr.lower() for k in ("koşul", "kosul", "condition", "not", "note"))
                }
                for r_i, row in enumerate(rows, first_body_row):
                    row_hdr = list(dict.fromkeys(filter(None, row[:label_width]))) if len(row) > 1 else []
                    cond_val: str | None = None
                    for c_j in sorted(condition_cols):
                        if c_j < len(row) and row[c_j]:
                            cond_val = row[c_j]
                            break

                    for c_i, cell_val in enumerate(row):
                        if not cell_val:
                            continue
                        if c_i < label_width and len(row) > label_width:
                            continue
                        if c_i in condition_cols and len(row) > len(condition_cols) + 1:
                            continue
                        col_hdr = [col_headers[c_i]] if c_i < len(col_headers) and col_headers[c_i] else []
                        cell = grid[r_i][c_i]
                        if (cell.start_row_offset_idx, cell.start_col_offset_idx) != (r_i, c_i):
                            continue
                        cell_bbox = _docling_bbox_to_top_left(cell.bbox, pw, ph)
                        num_v, unit_v, canon_num, canon_u, cell_note = parse_cell_number(
                            cell_val, col_hdr[0] if col_hdr else ""
                        )
                        condition = "; ".join(filter(None, (cond_val, cell_note))) or None
                        synthesized = " — ".join(
                            part
                            for part in [
                                " / ".join(current_section),
                                " / ".join(row_hdr),
                                " / ".join(col_hdr),
                                cell_val,
                                f"({cond_val})" if cond_val and cell_val != cond_val else "",
                            ]
                            if part
                        )
                        c_raw, c_exact = extract_identifiers(synthesized)
                        raw_elements.append(
                            EvidenceElement(
                                tenant_id=tenant_id,
                                family_id=family_id,
                                revision_id=revision_id,
                                ingestion_run_id=ingestion_run_id,
                                page_number=global_page,
                                bbox=cell_bbox,
                                section_path=list(current_section),
                                element_type="table_cell",
                                raw_text=synthesized,
                                normalized_text=_normalize_whitespace(synthesized),
                                identifiers_raw=c_raw,
                                identifiers_exact=c_exact,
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
                                    f"{revision_id}:{global_page}:{table_id}:r{r_i}:c{c_i}:{synthesized}".encode(
                                        "utf-8"
                                    )
                                ),
                                parser_name=self.parser_name,
                                parser_version=self._docling_version,
                                config_hash=self.config_hash,
                                confidence=0.96,
                                quality_flags=["docling_table_cell"],
                            )
                        )
                continue

            # Text / Heading / List / Caption item
            text_val = normalize_unicode_punctuation(getattr(item, "text", "") or "").strip()
            if not text_val:
                continue
            norm_val = _normalize_whitespace(text_val)
            if "section_header" in label_str or "title" in label_str:
                el_type: ElementType = "heading"
                current_section = [norm_val]
            elif "list_item" in label_str:
                el_type = "list_item"
            elif "caption" in label_str:
                el_type = "figure_caption"
            else:
                el_type = "paragraph"

            contextual = (
                f"{' / '.join(current_section)} — {norm_val}"
                if current_section and el_type != "heading"
                else norm_val
            )
            id_raw, id_exact = extract_identifiers(contextual)
            raw_elements.append(
                EvidenceElement(
                    tenant_id=tenant_id,
                    family_id=family_id,
                    revision_id=revision_id,
                    ingestion_run_id=ingestion_run_id,
                    page_number=global_page,
                    bbox=bbox,
                    section_path=list(current_section),
                    element_type=el_type,
                    raw_text=text_val,
                    normalized_text=contextual,
                    identifiers_raw=id_raw,
                    identifiers_exact=id_exact,
                    source_hash=sha256_bytes(
                        f"{revision_id}:{global_page}:dl_txt:{len(raw_elements)}:{text_val}".encode("utf-8")
                    ),
                    parser_name=self.parser_name,
                    parser_version=self._docling_version,
                    config_hash=self.config_hash,
                    confidence=0.92,
                    quality_flags=["docling_parsed"],
                )
            )

        extracted_pages = {element.page_number for element in raw_elements}
        for page_number in range(page_offset + 1, page_offset + page_count + 1):
            if page_number in extracted_pages:
                continue
            raw_elements.append(
                EvidenceElement(
                    tenant_id=tenant_id,
                    family_id=family_id,
                    revision_id=revision_id,
                    ingestion_run_id=ingestion_run_id,
                    page_number=page_number,
                    bbox=None,
                    section_path=[],
                    element_type="paragraph",
                    raw_text="",
                    normalized_text="",
                    identifiers_raw=[],
                    identifiers_exact=[],
                    source_hash=sha256_bytes(f"{revision_id}:{page_number}:empty_needs_review".encode("utf-8")),
                    parser_name=self.parser_name,
                    parser_version=self._docling_version,
                    config_hash=self.config_hash,
                    confidence=0.0,
                    quality_flags=["empty_extraction", "needs_review"],
                )
            )

        return self.chunker.refine_elements(sorted(raw_elements, key=lambda element: element.page_number))


@dataclass(frozen=True)
class RoutingDecision:
    page_number: int
    chosen_tier: str  # "native_fast" | "docling_layout_ocr"
    reason: str


class AdaptiveDocumentParser:
    """Routes clean text pages to fast PyMuPDF native extraction and escalates scanned/complex pages to Docling."""

    def __init__(
        self,
        *,
        native_parser: BaselineDocumentParser | None = None,
        heavy_parser: DoclingLayoutOCRAdapter | None = None,
        chunker: LayoutAwareChunker | None = None,
    ):
        self.chunker = chunker or LayoutAwareChunker()
        self.native_parser = native_parser or BaselineDocumentParser()
        self.heavy_parser = heavy_parser or DoclingLayoutOCRAdapter(chunker=self.chunker)
        self.config_hash = canonical_digest(
            {
                "router": "adaptive-v1",
                "native": self.native_parser.config_hash,
                "heavy": self.heavy_parser.config_hash,
                "chunker": self.chunker.config_hash,
            }
        )

    def parse_document(
        self,
        *,
        data: bytes,
        mime_type: str,
        tenant_id: str,
        family_id: UUID,
        revision_id: UUID,
        ingestion_run_id: UUID,
    ) -> tuple[list[EvidenceElement], list[PageProfile], list[RoutingDecision]]:
        if mime_type in ("image/png", "image/jpeg"):
            els = self.heavy_parser.parse_document(
                data=data,
                mime_type=mime_type,
                tenant_id=tenant_id,
                family_id=family_id,
                revision_id=revision_id,
                ingestion_run_id=ingestion_run_id,
            )
            decisions = [RoutingDecision(page_number=1, chosen_tier="docling_layout_ocr", reason="image_input")]
            return els, [], decisions

        profiles = self.native_parser.preflight_pdf(data)
        decisions = []
        all_elements: list[EvidenceElement] = []

        with fitz.open(stream=data, filetype="pdf") as full_doc:
            for idx, prof in enumerate(profiles):
                single_doc = fitz.open()
                single_doc.insert_pdf(full_doc, from_page=idx, to_page=idx)
                single_bytes = single_doc.tobytes()
                single_doc.close()

                # Escalate ONLY when OCR is needed or garbled characters appear; clean vector tables
                # with clear digital borders are checked first via native table extraction, escalating if empty.
                complex_layout = (
                    prof.detected_table_count >= 2
                    or (prof.vector_drawing_count >= 250 and prof.image_area_ratio >= 0.20)
                )
                if prof.needs_ocr or prof.replacement_char_ratio > 0.01 or complex_layout:
                    if prof.needs_ocr:
                        reason = "needs_ocr"
                    elif prof.replacement_char_ratio > 0.01:
                        reason = "garbled_font_encoding"
                    else:
                        reason = "complex_table_or_vector_layout"
                    decisions.append(
                        RoutingDecision(page_number=prof.page_number, chosen_tier="docling_layout_ocr", reason=reason)
                    )
                    page_els = self.heavy_parser.parse_document(
                        data=single_bytes,
                        mime_type="application/pdf",
                        tenant_id=tenant_id,
                        family_id=family_id,
                        revision_id=revision_id,
                        ingestion_run_id=ingestion_run_id,
                        page_offset=idx,
                    )
                    all_elements.extend(page_els)
                else:
                    native_els, _ = self.native_parser.parse_document(
                        data=single_bytes,
                        mime_type="application/pdf",
                        tenant_id=tenant_id,
                        family_id=family_id,
                        revision_id=revision_id,
                        ingestion_run_id=ingestion_run_id,
                    )
                    # Fix page_number offset from single-page slice -> global page_number
                    fixed_native = [
                        el.model_copy(update={"page_number": prof.page_number, "config_hash": self.config_hash})
                        for el in self.chunker.refine_elements(native_els)
                    ]
                    if not fixed_native or any("needs_review" in e.quality_flags for e in fixed_native):
                        decisions.append(
                            RoutingDecision(
                                page_number=prof.page_number,
                                chosen_tier="docling_layout_ocr",
                                reason="native_low_confidence_escalation",
                            )
                        )
                        page_els = self.heavy_parser.parse_document(
                            data=single_bytes,
                            mime_type="application/pdf",
                            tenant_id=tenant_id,
                            family_id=family_id,
                            revision_id=revision_id,
                            ingestion_run_id=ingestion_run_id,
                            page_offset=idx,
                        )
                        all_elements.extend(page_els)
                    else:
                        decisions.append(
                            RoutingDecision(
                                page_number=prof.page_number,
                                chosen_tier="native_fast",
                                reason="clean_digital_page",
                            )
                        )
                        all_elements.extend(fixed_native)

        return all_elements, profiles, decisions
