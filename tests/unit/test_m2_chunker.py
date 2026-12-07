"""Unit tests for M2 LayoutAwareChunker (pure DocFlow parsing layer)."""

from __future__ import annotations

from uuid import uuid4

from docflow.core.canonical import sha256_bytes
from docflow.domain.models import BoundingBox, EvidenceElement
from docflow.parsing.chunker import LayoutAwareChunker


def _make_el(
    *,
    text: str,
    el_type: str = "paragraph",
    page: int = 1,
    section: list[str] | None = None,
    y0: float = 100.0,
    y1: float = 130.0,
    run_id=None,
    rev_id=None,
) -> EvidenceElement:
    rid = rev_id or uuid4()
    ig_id = run_id or uuid4()
    return EvidenceElement(
        tenant_id="t1",
        family_id=uuid4(),
        revision_id=rid,
        ingestion_run_id=ig_id,
        page_number=page,
        bbox=BoundingBox(x0=50.0, y0=y0, x1=500.0, y1=y1, page_width=595.0, page_height=842.0),
        section_path=section or ["1. Bakım"],
        element_type=el_type,  # type: ignore[arg-type]
        raw_text=text,
        normalized_text=text,
        source_hash=sha256_bytes(text.encode("utf-8")),
        parser_name="test",
        parser_version="1",
        config_hash="c" * 64,
    )


def test_layout_aware_chunker_merges_short_prose_and_splits_oversized() -> None:
    chunker = LayoutAwareChunker(max_chars=240, min_merge_chars=120, overlap_chars=40)
    rev_id, run_id = uuid4(), uuid4()
    short1 = _make_el(text="AX-200A vanası montaj öncesi temizlenir.", y0=100, y1=115, rev_id=rev_id, run_id=run_id)
    short2 = _make_el(text="Conta yüzeyinde çizik olmamalıdır.", y0=120, y1=135, rev_id=rev_id, run_id=run_id)
    long_txt = " ".join(f"Adım {i}: Basınç hattı 14 bar değerinde test edilir." for i in range(1, 14))
    long_el = _make_el(text=long_txt, page=2, section=["2. Test"], y0=80, y1=320, rev_id=rev_id, run_id=run_id)

    refined = chunker.refine_elements([short1, short2, long_el])
    p1_els = [e for e in refined if e.page_number == 1]
    p2_els = [e for e in refined if e.page_number == 2]

    assert len(p1_els) == 1
    assert "AX-200A" in p1_els[0].identifiers_exact
    assert p1_els[0].bbox is not None
    assert p1_els[0].bbox.y0 == 100.0 and p1_els[0].bbox.y1 == 135.0
    assert len(p2_els) >= 3
