"""Generate openly distributable synthetic TR/EN technical mini-corpus (3 families, 9 revisions) + gold set."""
from __future__ import annotations

import io
import json
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image, ImageDraw, ImageFilter

FIXTURES_DIR = Path(__file__).resolve().parent
DOCS_DIR = FIXTURES_DIR / "corpus"


def _find_unicode_font() -> str | None:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def _build_native_pdf_with_table(
    *,
    title: str,
    subtitle: str,
    section_heading: str,
    intro_paragraph: str,
    table_headers: list[str],
    table_rows: list[list[str]],
    footer_note: str,
) -> bytes:
    """Create a clean native digital PDF with bordered vector table and Unicode Turkish/English text."""
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)  # A4 points
    font_file = _find_unicode_font()
    font_name = "F0" if font_file else "helv"
    if font_file:
        page.insert_font(fontname=font_name, fontfile=font_file)

    page.insert_text((50, 55), title, fontsize=16, fontname=font_name)
    page.insert_text((50, 78), subtitle, fontsize=10, fontname=font_name)
    page.insert_text((50, 115), section_heading, fontsize=13, fontname=font_name)
    page.insert_textbox(
        fitz.Rect(50, 130, 545, 195),
        intro_paragraph,
        fontsize=10,
        fontname=font_name,
    )

    # Draw bordered table so layout/table detectors extract exact cell structure and bboxes
    all_rows = [table_headers] + table_rows
    n_cols = len(table_headers)
    col_widths = [185, 115, 195] if n_cols == 3 else [int(495 / n_cols)] * n_cols
    top_y = 215

    y = top_y
    for r_idx, row in enumerate(all_rows):
        # PyMuPDF omits the entire cell when the wrapped text does not fit.
        # Measure with the selected font before drawing so the grid still aligns.
        row_h = 28.0
        x = 50
        for w, cell_text in zip(col_widths, row, strict=True):
            inner = fitz.Rect(x + 6, y + 6, x + w - 6, y + row_h - 4)
            remaining = page.new_shape().insert_textbox(inner, cell_text, fontsize=9.5, fontname=font_name)
            if remaining < 0:
                row_h += 1 - remaining
            x += w

        x = 50
        for w, cell_text in zip(col_widths, row, strict=True):
            rect = fitz.Rect(x, y, x + w, y + row_h)
            fill = (0.92, 0.94, 0.97) if r_idx == 0 else None
            page.draw_rect(rect, color=(0.2, 0.2, 0.2), fill=fill, width=0.8)
            inner = fitz.Rect(x + 6, y + 6, x + w - 6, y + row_h - 4)
            if page.insert_textbox(inner, cell_text, fontsize=9.5, fontname=font_name) < 0:
                raise ValueError(f"Fixture table cell did not fit: {cell_text!r}")
            x += w
        y += row_h

    page.insert_textbox(
        fitz.Rect(50, y + 25, 545, y + 90),
        footer_note,
        fontsize=9.5,
        fontname=font_name,
    )
    return doc.tobytes(garbage=4, deflate=True)


def _build_scanned_pdf(lines: list[str]) -> bytes:
    """Create a true rasterized image-only PDF (no native text layer, slight scan blur/noise)."""
    img = Image.new("RGB", (1240, 1754), color=(248, 247, 242))
    draw = ImageDraw.Draw(img)
    y = 110
    for idx, line in enumerate(lines):
        draw.text((90, y), line, fill=(25, 25, 25))
        y += 55 if idx > 0 else 75
    # Draw a simple box around the inspection spec
    draw.rectangle([80, 240, 1140, 560], outline=(60, 60, 60), width=2)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.4))

    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=png_bytes)
    return doc.tobytes(garbage=4, deflate=True)


def generate_corpus() -> dict:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    files: dict[str, bytes] = {}

    # --- FAMILY 1: AX-200 Endüstriyel Pompa Bakım Kılavuzu (TR) ---
    files["ax200_r1.pdf"] = _build_native_pdf_with_table(
        title="AX-200 Endüstriyel Pompa Bakım Kılavuzu",
        subtitle="Belge Kodu: AX-200 | Revizyon: R1 (Onaylı) | Yürürlük: 2025-01-01",
        section_heading="1. Periyodik Bakım ve İşletme Sınırları",
        intro_paragraph=(
            "Bu kılavuz AX-200 serisi santrifüj pompaların standart periyodik bakım aralıklarını ve "
            "işletme basınç sınırlarını tanımlar."
        ),
        table_headers=["Parametre", "Değer", "Koşul"],
        table_rows=[
            ["AX-200 Rulman Bakım Aralığı", "500 saat", "Standart sürekli çalışma"],
            ["AX-200 Maksimum Çalışma Basıncı", "12 bar", "Nominal hat basıncı"],
            ["AX-200 Salmastra Sıkma Torku", "45 Nm", "Kuru montaj"],
        ],
        footer_note="Uyarı: AX-200 pompalarında onaylı revizyon dışındaki taslak değerler sahada uygulanamaz.",
    )

    files["ax200_r2_a.pdf"] = _build_native_pdf_with_table(
        title="AX-200A Endüstriyel Pompa Bakım Kılavuzu",
        subtitle="Belge Kodu: AX-200 | Revizyon: R2-A (Onaylı, Varyant AX-200A) | Yürürlük: 2026-03-01",
        section_heading="1. Periyodik Bakım ve İşletme Sınırları",
        intro_paragraph=(
            "Bu revizyon yalnızca AX-200A güçlendirilmiş yataklı varyantı için R1 revizyonunun yerini alır."
        ),
        table_headers=["Parametre", "Değer", "Koşul"],
        table_rows=[
            ["AX-200A Rulman Bakım Aralığı", "750 saat", "Varyant AX-200A seramik rulman"],
            ["AX-200A Maksimum Çalışma Basıncı", "14 bar", "Varyant AX-200A gövde"],
            ["AX-200A Salmastra Sıkma Torku", "45 Nm", "Kuru montaj"],
        ],
        footer_note="Kapsam notu: Yalnızca AX-200A varyantında geçerlidir; AX-200B varyantı için R2-B kılavuzuna bakın.",
    )

    files["ax200_r2_b.pdf"] = _build_native_pdf_with_table(
        title="AX-200B Endüstriyel Pompa Bakım Kılavuzu",
        subtitle="Belge Kodu: AX-200 | Revizyon: R2-B (Onaylı, Varyant AX-200B) | Yürürlük: 2026-03-01",
        section_heading="1. Periyodik Bakım ve İşletme Sınırları",
        intro_paragraph=(
            "Bu revizyon yalnızca AX-200B yüksek sıcaklık varyantı için R1 revizyonunun yerini alır."
        ),
        table_headers=["Parametre", "Değer", "Koşul"],
        table_rows=[
            ["AX-200B Rulman Bakım Aralığı", "600 saat", "Varyant AX-200B yüksek sıcaklık"],
            ["AX-200B Maksimum Çalışma Basıncı", "12 bar", "Varyant AX-200B gövde"],
            ["AX-200B Salmastra Sıkma Torku", "50 Nm", "Termal genleşme paylı"],
        ],
        footer_note="Kapsam notu: Yalnızca AX-200B varyantında geçerlidir.",
    )

    files["ax200_r3_draft.pdf"] = _build_native_pdf_with_table(
        title="AX-200A Endüstriyel Pompa Bakım Kılavuzu — TASLAK",
        subtitle="Belge Kodu: AX-200 | Revizyon: R3-DRAFT (ONAYSIZ TASLAK) | Tarih: 2026-11-01",
        section_heading="1. Periyodik Bakım ve İşletme Sınırları",
        intro_paragraph=(
            "TASLAK BELGE: Mühendislik değerlendirmesindedir, saha bakım operasyonlarında kullanılamaz."
        ),
        table_headers=["Parametre", "Değer", "Koşul"],
        table_rows=[
            ["AX-200A Rulman Bakım Aralığı", "1000 saat", "Deneysel sentetik yağlama (ONAYSIZ)"],
            ["AX-200A Maksimum Çalışma Basıncı", "16 bar", "Test aşamasında"],
        ],
        footer_note="Bu revizyon onaylanmamıştır.",
    )

    # --- FAMILY 2: QC-710 Rotor Shaft Quality Inspection Procedure (EN + Scanned) ---
    files["qc710_r1_withdrawn.pdf"] = _build_native_pdf_with_table(
        title="QC-710 Rotor Shaft Quality Inspection Procedure",
        subtitle="Code: QC-710 | Revision: R1 (WITHDRAWN - SAFETY RECALL) | Valid: 2024-05-01",
        section_heading="SECTION 1 Dimensional Tolerances",
        intro_paragraph="RETROACTIVELY WITHDRAWN due to excessive vibration failures in field turbines.",
        table_headers=["Parameter", "Value", "Condition"],
        table_rows=[
            ["QC-710 Radial Runout Tolerance", "0.25 mm", "Obsolete unsafe specification"],
        ],
        footer_note="Do not use for historical or current release sign-off.",
    )

    files["qc710_r2_std.pdf"] = _build_native_pdf_with_table(
        title="QC-710 Rotor Shaft Quality Inspection Procedure",
        subtitle="Code: QC-710 | Revision: R2 (Approved) | Valid From: 2025-02-01",
        section_heading="SECTION 1 Dimensional Tolerances",
        intro_paragraph=(
            "Defines mandatory quality control tolerances for QC-710-STD standard rotor shafts."
        ),
        table_headers=["Parameter", "Value", "Condition"],
        table_rows=[
            ["QC-710-STD Radial Runout Tolerance", "0.05 mm", "Dial indicator at 20 C"],
            ["QC-710-STD Surface Roughness Limit", "0.8 um", "Bearing journal zone"],
        ],
        footer_note="Approved by Quality Assurance.",
    )

    files["qc710_r3_hd_scanned.pdf"] = _build_scanned_pdf(
        [
            "QC-710 Heavy-Duty Rotor Inspection Sheet (SCANNED COPY)",
            "Revision: R3-SCANNED | Variant: QC-710-HD | Valid From: 2026-07-01",
            "Parameter: QC-710-HD Radial Runout Tolerance = 0.12 mm",
            "Condition: Forged heavy-duty shaft ultrasonic & runout check",
        ]
    )

    # --- FAMILY 3: SB-404 Hydraulic Relief Valve Service Bulletin (TR/EN Conflict Pair) ---
    files["sb404_a.pdf"] = _build_native_pdf_with_table(
        title="SB-404 Hidrolik Tahliye Valfi Servis Bülteni A",
        subtitle="Belge Kodu: SB-404 | Bülten: SB-404-A (Onaylı, Otorite=100) | Yürürlük: 2026-04-01",
        section_heading="1. Tahliye Valfi Basınç Ayarı",
        intro_paragraph=(
            "Saha servis ekiplerinin SB-404 hidrolik tahliye valfi kalibrasyonunda uygulayacağı basınç değeri:"
        ),
        table_headers=["Parametre", "Değer", "Koşul"],
        table_rows=[
            ["SB-404 Tahliye Valfi Açma Basıncı", "180 bar", "Standart manifold hattı"],
        ],
        footer_note="Üretim Mühendisliği tarafından onaylanmıştır.",
    )

    files["sb404_b.pdf"] = _build_native_pdf_with_table(
        title="SB-404 Hidrolik Tahliye Valfi Servis Bülteni B",
        subtitle="Belge Kodu: SB-404 | Bülten: SB-404-B (Onaylı, Otorite=100) | Yürürlük: 2026-04-15",
        section_heading="1. Tahliye Valfi Basınç Ayarı",
        intro_paragraph=(
            "Hidrolik test laboratuvarının SB-404 tahliye valfi kalibrasyonu için yayınladığı yürürlükteki bülten:"
        ),
        table_headers=["Parametre", "Değer", "Koşul"],
        table_rows=[
            ["SB-404 Tahliye Valfi Açma Basıncı", "210 bar", "Standart manifold hattı"],
        ],
        footer_note="Kalite Güvence Mühendisliği tarafından eşit otoriteyle onaylanmıştır.",
    )

    for fname, raw in files.items():
        (DOCS_DIR / fname).write_bytes(raw)

    manifest = {
        "corpus_version": "m0-synthetic-v1",
        "license": "CC0-1.0 / Apache-2.0 (100% synthetic, openly distributable)",
        "reference_today": "2026-12-06",
        "families": [
            {
                "code": "AX-200",
                "title": "AX-200 Endüstriyel Pompa Bakım Kılavuzu",
                "document_type": "maintenance_manual",
                "data_classification": "synthetic",
                "revisions": [
                    {
                        "revision_label": "R1",
                        "filename": "ax200_r1.pdf",
                        "status": "approved",
                        "valid_from": "2025-01-01",
                        "status_effective_at": "2025-01-01T00:00:00Z",
                        "applicability": {"product_codes": ["AX-200"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "R2-A",
                        "filename": "ax200_r2_a.pdf",
                        "status": "approved",
                        "valid_from": "2026-03-01",
                        "status_effective_at": "2026-03-01T00:00:00Z",
                        "supersedes_label": "R1",
                        "applicability": {"product_codes": ["AX-200"], "variants": ["AX-200A"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "R2-B",
                        "filename": "ax200_r2_b.pdf",
                        "status": "approved",
                        "valid_from": "2026-03-01",
                        "status_effective_at": "2026-03-01T00:00:00Z",
                        "supersedes_label": "R1",
                        "applicability": {"product_codes": ["AX-200"], "variants": ["AX-200B"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "R3-DRAFT",
                        "filename": "ax200_r3_draft.pdf",
                        "status": "draft",
                        "valid_from": "2026-11-01",
                        "status_effective_at": "2026-11-01T00:00:00Z",
                        "supersedes_label": "R2-A",
                        "applicability": {"product_codes": ["AX-200"], "variants": ["AX-200A"]},
                        "authority_rank": 100,
                    },
                ],
            },
            {
                "code": "QC-710",
                "title": "QC-710 Rotor Shaft Quality Inspection Procedure",
                "document_type": "quality_procedure",
                "data_classification": "internal",
                "revisions": [
                    {
                        "revision_label": "R1",
                        "filename": "qc710_r1_withdrawn.pdf",
                        "status": "withdrawn",
                        "retroactive_withdrawn": True,
                        "valid_from": "2024-05-01",
                        "status_effective_at": "2025-01-15T00:00:00Z",
                        "applicability": {"product_codes": ["QC-710"], "variants": ["QC-710-STD"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "R2",
                        "filename": "qc710_r2_std.pdf",
                        "status": "approved",
                        "valid_from": "2025-02-01",
                        "status_effective_at": "2025-02-01T00:00:00Z",
                        "applicability": {"product_codes": ["QC-710"], "variants": ["QC-710-STD"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "R3-SCANNED",
                        "filename": "qc710_r3_hd_scanned.pdf",
                        "status": "approved",
                        "valid_from": "2026-07-01",
                        "status_effective_at": "2026-07-01T00:00:00Z",
                        "applicability": {"product_codes": ["QC-710"], "variants": ["QC-710-HD"]},
                        "authority_rank": 100,
                    },
                ],
            },
            {
                "code": "SB-404",
                "title": "SB-404 Hidrolik Tahliye Valfi Servis Bülteni",
                "document_type": "service_bulletin",
                "data_classification": "synthetic",
                "revisions": [
                    {
                        "revision_label": "SB-404-A",
                        "filename": "sb404_a.pdf",
                        "status": "approved",
                        "valid_from": "2026-04-01",
                        "status_effective_at": "2026-04-01T00:00:00Z",
                        "applicability": {"product_codes": ["SB-404"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "SB-404-B",
                        "filename": "sb404_b.pdf",
                        "status": "approved",
                        "valid_from": "2026-04-15",
                        "status_effective_at": "2026-04-15T00:00:00Z",
                        "applicability": {"product_codes": ["SB-404"]},
                        "authority_rank": 100,
                    },
                ],
            },
        ],
    }

    (FIXTURES_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Hand-verified gold evaluation set covering all modes & failure gates
    gold_questions = [
        {
            "id": "G01",
            "description": "AX-200A current maintenance interval ignores R1 (superseded) and R3-DRAFT (draft)",
            "query": "AX-200A rulman bakım aralığı kaç saat?",
            "mode": "current",
            "scope": {"family_code": "AX-200", "product_code": "AX-200", "variant": "AX-200A"},
            "expected_status": "answered",
            "expected_revisions": ["R2-A"],
            "expected_numeric": "750",
            "expected_unit": "saat",
        },
        {
            "id": "G02",
            "description": "AX-200B variant exact distinction (must not return AX-200A 750 saat)",
            "query": "AX-200B rulman bakım aralığı kaç saat?",
            "mode": "current",
            "scope": {"family_code": "AX-200", "product_code": "AX-200", "variant": "AX-200B"},
            "expected_status": "answered",
            "expected_revisions": ["R2-B"],
            "expected_numeric": "600",
            "expected_unit": "saat",
        },
        {
            "id": "G03",
            "description": "AX-200 missing variant context triggers fail-closed needs_context",
            "query": "AX-200 rulman bakım aralığı nedir?",
            "mode": "current",
            "scope": {"family_code": "AX-200", "product_code": "AX-200"},
            "expected_status": "needs_context",
            "expected_revisions": [],
            "expected_missing_context": ["variant"],
        },
        {
            "id": "G04",
            "description": "AX-200 historical as_of query before R2 effective date returns R1 (500 saat)",
            "query": "AX-200 rulman bakım aralığı kaç saat?",
            "mode": "as_of",
            "effective_date": "2025-08-15",
            "scope": {"family_code": "AX-200", "product_code": "AX-200"},
            "expected_status": "answered",
            "expected_revisions": ["R1"],
            "expected_numeric": "500",
            "expected_unit": "saat",
        },
        {
            "id": "G05",
            "description": "Explicit revision query on R3-DRAFT returns 1000 saat with operational_valid=False",
            "query": "AX-200A rulman bakım aralığı kaç saat?",
            "mode": "revision",
            "explicit_revision_label": "R3-DRAFT",
            "scope": {"family_code": "AX-200"},
            "expected_status": "answered",
            "expected_operational_valid": False,
            "expected_revisions": ["R3-DRAFT"],
            "expected_numeric": "1000",
            "expected_unit": "saat",
        },
        {
            "id": "G06",
            "description": "QC-710-STD English radial runout tolerance returns R2 (0.05 mm)",
            "query": "What is the QC-710-STD radial runout tolerance?",
            "mode": "current",
            "scope": {"family_code": "QC-710", "product_code": "QC-710", "variant": "QC-710-STD"},
            "expected_status": "answered",
            "expected_revisions": ["R2"],
            "expected_numeric": "0.05",
            "expected_unit": "mm",
        },
        {
            "id": "G07",
            "description": "Retroactively withdrawn QC-710 R1 is blocked even on historical as_of date",
            "query": "What is the QC-710 radial runout tolerance?",
            "mode": "as_of",
            "effective_date": "2024-09-01",
            "scope": {"family_code": "QC-710", "product_code": "QC-710", "variant": "QC-710-STD"},
            "expected_status": "insufficient_evidence",
            "expected_revisions": [],
        },
        {
            "id": "G08",
            "description": "Scanned image-only PDF without OCR fails closed (insufficient_evidence, never hallucinates)",
            "query": "What is the QC-710-HD radial runout tolerance?",
            "mode": "current",
            "scope": {"family_code": "QC-710", "product_code": "QC-710", "variant": "QC-710-HD"},
            "expected_status": "insufficient_evidence",
            "expected_revisions": [],
        },
        {
            "id": "G09",
            "description": "Competing equal-authority bulletins SB-404-A (180 bar) vs SB-404-B (210 bar) surface conflict",
            "query": "SB-404 tahliye valfi açma basıncı kaç bar?",
            "mode": "current",
            "scope": {"family_code": "SB-404", "product_code": "SB-404"},
            "expected_status": "conflict",
            "expected_revisions": ["SB-404-A", "SB-404-B"],
        },
        {
            "id": "G10",
            "description": "Out-of-domain unanswerable question abstains with insufficient_evidence",
            "query": "Fabrika yemekhane saatleri ve servis güzergahı nedir?",
            "mode": "current",
            "scope": {"family_code": "SB-404", "product_code": "SB-404"},
            "expected_status": "insufficient_evidence",
            "expected_revisions": [],
        },
    ]

    with (FIXTURES_DIR / "gold_m0.jsonl").open("w", encoding="utf-8") as f:
        for item in gold_questions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    return manifest


if __name__ == "__main__":
    m = generate_corpus()
    total_revs = sum(len(f["revisions"]) for f in m["families"])
    print(f"Generated {len(m['families'])} families, {total_revs} PDF revisions, and 10 gold items in {FIXTURES_DIR}")
