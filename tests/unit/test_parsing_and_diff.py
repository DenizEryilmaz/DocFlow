"""Unit tests for baseline chunking, scanned PDF OCR fallback/hook, and structural element diffing."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import fitz

from docflow.parsing.diff import diff_element_lists
from docflow.parsing.pdf_backend import BaselineDocumentParser
from fixtures.generate_mini_corpus import generate_corpus


def test_long_paragraph_overlapping_chunking_preserves_section_and_bbox() -> None:
    from fixtures.generate_mini_corpus import _find_unicode_font

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    font_file = _find_unicode_font()
    font_name = "F0" if font_file else "helv"
    if font_file:
        page.insert_font(fontname=font_name, fontfile=font_file)
    page.insert_text((50, 60), "1. Uzun Teknik Açıklama", fontsize=14, fontname=font_name)
    long_text = " ".join(f"AX-500 modülü test adımı {i} basınç doğrulaması." for i in range(1, 35))
    page.insert_textbox(fitz.Rect(50, 90, 540, 500), long_text, fontsize=10, fontname=font_name)
    pdf_bytes = doc.tobytes()

    parser = BaselineDocumentParser(max_chunk_chars=220, chunk_overlap_chars=40)
    elements, profiles = parser.parse_document(
        data=pdf_bytes,
        mime_type="application/pdf",
        tenant_id="t1",
        family_id=uuid4(),
        revision_id=uuid4(),
        ingestion_run_id=uuid4(),
    )
    assert len(profiles) == 1
    paragraphs = [el for el in elements if el.element_type == "paragraph"]
    assert len(paragraphs) >= 3
    for p in paragraphs:
        assert p.page_number == 1
        assert p.bbox is not None
        assert p.section_path == ["1. Uzun Teknik Açıklama"]
        assert "AX-500" in p.identifiers_exact


def test_scanned_pdf_flags_needs_review_without_ocr_and_extracts_with_ocr() -> None:
    from fixtures.generate_mini_corpus import _build_scanned_pdf

    raw_scanned = _build_scanned_pdf(["QC-710-HD Tolerance = 0.12 mm"])
    fid, rid, run_id = uuid4(), uuid4(), uuid4()

    els_no_ocr, profs = BaselineDocumentParser(ocr_fn=None).parse_document(
        data=raw_scanned,
        mime_type="application/pdf",
        tenant_id="t1",
        family_id=fid,
        revision_id=rid,
        ingestion_run_id=run_id,
    )
    assert profs[0].needs_ocr is True
    assert "needs_review" in els_no_ocr[0].quality_flags
    assert els_no_ocr[0].raw_text == ""

    els_ocr, _ = BaselineDocumentParser(
        ocr_fn=lambda _img, _p: ["QC-710-HD Radial Runout Tolerance = 0.12 mm"]
    ).parse_document(
        data=raw_scanned,
        mime_type="application/pdf",
        tenant_id="t1",
        family_id=fid,
        revision_id=rid,
        ingestion_run_id=uuid4(),
    )
    assert "ocr_extracted" in els_ocr[0].quality_flags
    assert "QC-710-HD" in els_ocr[0].identifiers_exact


def test_compare_aligns_modified_table_cells_across_revisions() -> None:
    generate_corpus()
    root = Path(__file__).resolve().parents[2]
    r1_bytes = (root / "fixtures" / "corpus" / "ax200_r1.pdf").read_bytes()
    r2_bytes = (root / "fixtures" / "corpus" / "ax200_r2_a.pdf").read_bytes()

    parser = BaselineDocumentParser()
    els1, _ = parser.parse_document(
        data=r1_bytes,
        mime_type="application/pdf",
        tenant_id="t1",
        family_id=uuid4(),
        revision_id=uuid4(),
        ingestion_run_id=uuid4(),
    )
    els2, _ = parser.parse_document(
        data=r2_bytes,
        mime_type="application/pdf",
        tenant_id="t1",
        family_id=uuid4(),
        revision_id=uuid4(),
        ingestion_run_id=uuid4(),
    )
    changes = diff_element_lists(els1, els2)
    modified = [c for c in changes if c.change_type == "modified" and c.before_numeric is not None]
    assert any(c.before_numeric == Decimal("500") and c.after_numeric == Decimal("750") for c in modified)
    assert any(c.before_numeric == Decimal("12") and c.after_numeric == Decimal("14") for c in modified)
