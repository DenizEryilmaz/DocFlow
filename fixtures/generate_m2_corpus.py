"""Generate expanded M2 TR/EN technical corpus (6 families, 18 revisions: native, scanned, mixed, regional, close-SKU)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import fitz
from PIL import Image, ImageDraw, ImageFont

from fixtures.generate_mini_corpus import (
    _build_native_pdf_with_table,
    _build_scanned_pdf,
    _find_unicode_font,
    generate_corpus as generate_m0_base,
)

FIXTURES_DIR = Path(__file__).resolve().parent
M2_DOCS_DIR = FIXTURES_DIR / "corpus_m2"


def _load_pil_font(size: int = 30) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _find_unicode_font()
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except Exception:
            pass
    return ImageFont.load_default()


def _build_crisp_scanned_pdf(lines: list[str]) -> bytes:
    """Create a realistic 200-DPI rasterized scanned engineering sheet with legible TrueType glyphs (zero PDF text)."""
    img = Image.new("RGB", (1654, 2339), color=(250, 249, 245))
    draw = ImageDraw.Draw(img)
    title_font = _load_pil_font(38)
    body_font = _load_pil_font(30)

    y = 120
    for idx, line in enumerate(lines):
        fnt = title_font if idx == 0 else body_font
        draw.text((110, y), line, fill=(20, 20, 20), font=fnt)
        y += 85 if idx == 0 else 68

    draw.rectangle([95, 255, 1550, y + 30], outline=(50, 50, 50), width=3)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(0, 0, 595, 842), stream=buf.getvalue())
    return doc.tobytes(garbage=4, deflate=True)


def _build_mixed_two_page_pdf(
    *,
    p1_title: str,
    p1_heading: str,
    p1_prose: str,
    p2_scanned_lines: list[str],
) -> bytes:
    """Page 1 is clean native digital PDF; Page 2 is a scanned raster image page without native text."""
    doc = fitz.open()
    font_file = _find_unicode_font()
    font_name = "F0" if font_file else "helv"

    p1 = doc.new_page(width=595, height=842)
    if font_file:
        p1.insert_font(fontname=font_name, fontfile=font_file)
    p1.insert_text((50, 60), p1_title, fontsize=16, fontname=font_name)
    p1.insert_text((50, 105), p1_heading, fontsize=13, fontname=font_name)
    p1.insert_textbox(fitz.Rect(50, 125, 545, 420), p1_prose, fontsize=10.5, fontname=font_name)

    # Append scanned second page
    scanned_bytes = _build_crisp_scanned_pdf(p2_scanned_lines)
    with fitz.open(stream=scanned_bytes, filetype="pdf") as sc_doc:
        doc.insert_pdf(sc_doc)

    return doc.tobytes(garbage=4, deflate=True)


def generate_m2_corpus() -> dict:
    # Ensure M0 base exists and copy/upgrade into M2 corpus dir
    m0 = generate_m0_base()
    M2_DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for p in (FIXTURES_DIR / "corpus").glob("*.pdf"):
        (M2_DOCS_DIR / p.name).write_bytes(p.read_bytes())

    # Upgrade QC-710 R3 scanned PDF to crisp 200-DPI TrueType scan so real OCR engines read exact numbers cleanly
    (M2_DOCS_DIR / "qc710_r3_hd_scanned.pdf").write_bytes(
        _build_crisp_scanned_pdf(
            [
                "QC-710 Heavy-Duty Rotor Inspection Sheet",
                "Revision: R3-SCANNED | Variant: QC-710-HD | Valid: 2026-07-01",
                "SECTION 1 Dimensional Tolerances",
                "QC-710-HD Radial Runout Tolerance: 0.12 mm",
                "QC-710-HD Ultrasonic Probe Frequency: 10 MHz",
            ]
        )
    )

    # --- FAMILY 4: EL-330 HV Circuit Breaker (TR, Mixed Native + Scanned 2-Page PDF) ---
    (M2_DOCS_DIR / "el330_r1.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="EL-330 Orta Gerilim Kesici Teknik Kılavuzu",
            subtitle="Kod: EL-330 | Revizyon: R1 (Onaylı) | Yürürlük: 2024-06-01",
            section_heading="1. Elektriksel Karakteristikler",
            intro_paragraph="EL-330 kesicisinin ilk nesil kısa devre kesme kapasitesi ve mekanik ömür değerleri:",
            table_headers=["Parametre", "Değer", "Koşul"],
            table_rows=[
                ["EL-330 Kısa Devre Kesme Akımı", "31.5 kA", "36 kV şebeke gerilimi"],
                ["EL-330 Açma Süresi", "45 ms", "Nominal bobin gerilimi"],
            ],
            footer_note="2026 revizyonu ile güncellenmiştir.",
        )
    )

    (M2_DOCS_DIR / "el330_r2_mixed.pdf").write_bytes(
        _build_mixed_two_page_pdf(
            p1_title="EL-330 Orta Gerilim Kesici Teknik Kılavuzu (R2)",
            p1_heading="1. Genel İşletme ve Güvenlik Kuralları",
            p1_prose=(
                "EL-330 vakumlu kesici modülü trafo merkezlerinde fider koruması amacıyla kullanılır. "
                "SF6 gazı içermez. Mekanik kilitleme tertibatı kesici kapalıyken ayırıcı manevrasını engeller. "
                "Onaylı kısa devre test tablosu Sayfa 2'deki taranmış laboratuvar sertifikasında yer almaktadır."
            ),
            p2_scanned_lines=[
                "EL-330 Tip Test Sertifikası Ek Sayfası (R2 Onaylı)",
                "2. Onaylı Elektriksel Sınır Değerleri",
                "EL-330 Kısa Devre Kesme Akımı: 40 kA",
                "EL-330 Maksimum Açma Süresi: 35 ms",
                "Koşul: IEC 62271-100 onaylı 2026 yükseltmesi",
            ],
        )
    )

    (M2_DOCS_DIR / "el330_r3_draft.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="EL-330 Orta Gerilim Kesici — R3 TASLAK",
            subtitle="Kod: EL-330 | Revizyon: R3-DRAFT (Taslak) | Tarih: 2026-11-15",
            section_heading="1. Elektriksel Karakteristikler",
            intro_paragraph="TASLAK: Henüz tip testi tamamlanmamış hedef değerlerdir.",
            table_headers=["Parametre", "Değer", "Koşul"],
            table_rows=[
                ["EL-330 Kısa Devre Kesme Akımı", "50 kA", "Prototip hedefi"],
            ],
            footer_note="Onaysız taslak belge.",
        )
    )

    # --- FAMILY 5: PN-880 Pneumatic Actuator (EN, Region EU/NA + Close-SKU PN-880 vs PN-880X) ---
    (M2_DOCS_DIR / "pn880_eu.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="PN-880 Pneumatic Valve Actuator Specification (EU)",
            subtitle="Code: PN-880 | Revision: R1-EU (Approved, Region=EU) | Valid: 2025-05-01",
            section_heading="SECTION 1 Operating Pressure and Torque",
            intro_paragraph="Applicable strictly to European Union PED-compliant PN-880 installations.",
            table_headers=["Parameter", "Value", "Condition"],
            table_rows=[
                ["PN-880 Maximum Supply Pressure", "8 bar", "PED 2014/68/EU limit"],
                ["PN-880 Breakaway Torque", "120 Nm", "Dry air at 6 bar"],
            ],
            footer_note="Region scope: EU only.",
        )
    )

    (M2_DOCS_DIR / "pn880_na.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="PN-880 Pneumatic Valve Actuator Specification (North America)",
            subtitle="Code: PN-880 | Revision: R1-NA (Approved, Region=NA) | Valid: 2025-05-01",
            section_heading="SECTION 1 Operating Pressure and Torque",
            intro_paragraph="Applicable strictly to North American ASME-compliant PN-880 installations.",
            table_headers=["Parameter", "Value", "Condition"],
            table_rows=[
                ["PN-880 Maximum Supply Pressure", "10 bar", "ASME plant header"],
                ["PN-880 Breakaway Torque", "145 Nm", "Dry air at 7 bar"],
            ],
            footer_note="Region scope: NA only.",
        )
    )

    (M2_DOCS_DIR / "pn880x_r1.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="PN-880X Extreme-Pressure Actuator Specification",
            subtitle="Code: PN-880X | Revision: R1 (Approved) | Valid: 2025-09-01",
            section_heading="SECTION 1 Operating Pressure and Torque",
            intro_paragraph="Dedicated specification for heavy subsea model PN-880X (distinct from standard PN-880).",
            table_headers=["Parameter", "Value", "Condition"],
            table_rows=[
                ["PN-880X Maximum Supply Pressure", "16 bar", "Subsea reinforced cylinder"],
                ["PN-880X Breakaway Torque", "310 Nm", "High-pressure supply"],
            ],
            footer_note="Applies solely to PN-880X.",
        )
    )

    # --- FAMILY 6: TH-510 Heat Treatment Furnace (TR, Authority Rank 200 vs 100 + Semantic Paraphrase) ---
    (M2_DOCS_DIR / "th510_plant_note.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="TH-510 Isıl İşlem Fırını Saha İşletme Notu",
            subtitle="Kod: TH-510 | Revizyon: RN-1 (Onaylı, Yerel Saha Notu Otorite=100) | Yürürlük: 2026-01-10",
            section_heading="1. Sıcaklık Kalibrasyon Sınırları",
            intro_paragraph=(
                "Yerel atölye geçici uygulama notudur; kurumsal kalite standardı yayınlandığında üst otorite geçerlidir."
            ),
            table_headers=["Parametre", "Değer", "Koşul"],
            table_rows=[
                ["TH-510 Maksimum Sıcaklık Sapması", "8 C", "Geçici saha toleransı"],
                ["TH-510 Kalibrasyon Periyodu", "180 gün", "Altı aylık kontrol"],
            ],
            footer_note="Otorite seviyesi: 100 (Yerel tesis notu).",
        )
    )

    (M2_DOCS_DIR / "th510_corp_std.pdf").write_bytes(
        _build_native_pdf_with_table(
            title="TH-510 Kurumsal Isıl İşlem Kalite Standardı",
            subtitle="Kod: TH-510 | Revizyon: STD-2 (Onaylı, Kurumsal Standart Otorite=200) | Yürürlük: 2026-02-01",
            section_heading="1. Sıcaklık Kalibrasyon Sınırları",
            intro_paragraph=(
                "Havacılık parçalarının ısıl işlem gördüğü TH-510 kamara fırınlarında ısıl homojenlik sapması "
                "ve termokupl doğrulama sıklığı bu üst standartla sınırlandırılmıştır."
            ),
            table_headers=["Parametre", "Değer", "Koşul"],
            table_rows=[
                ["TH-510 Maksimum Sıcaklık Sapması", "3 C", "AMS2750 Sınıf 1 zorunlu sınır"],
                ["TH-510 Kalibrasyon Periyodu", "90 gün", "Üç aylık pirometri testi"],
            ],
            footer_note="Otorite seviyesi: 200 (Kurumsal Kalite Direktörlüğü Standardı).",
        )
    )

    manifest_m2 = {
        "corpus_version": "m2-dev-v1",
        "license": "CC0-1.0 / Apache-2.0 (100% synthetic)",
        "reference_today": "2026-12-06",
        "families": [
            *m0["families"],
            {
                "code": "EL-330",
                "title": "EL-330 Orta Gerilim Kesici Teknik Kılavuzu",
                "document_type": "datasheet",
                "data_classification": "synthetic",
                "revisions": [
                    {
                        "revision_label": "EL-R1",
                        "filename": "el330_r1.pdf",
                        "status": "approved",
                        "valid_from": "2024-06-01",
                        "status_effective_at": "2024-06-01T00:00:00Z",
                        "applicability": {"product_codes": ["EL-330"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "EL-R2",
                        "filename": "el330_r2_mixed.pdf",
                        "status": "approved",
                        "valid_from": "2026-01-15",
                        "status_effective_at": "2026-01-15T00:00:00Z",
                        "supersedes_label": "EL-R1",
                        "applicability": {"product_codes": ["EL-330"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "EL-R3-DRAFT",
                        "filename": "el330_r3_draft.pdf",
                        "status": "draft",
                        "valid_from": "2026-11-15",
                        "status_effective_at": "2026-11-15T00:00:00Z",
                        "supersedes_label": "EL-R2",
                        "applicability": {"product_codes": ["EL-330"]},
                        "authority_rank": 100,
                    },
                ],
            },
            {
                "code": "PN-880",
                "title": "PN-880 / PN-880X Pneumatic Actuator Specifications",
                "document_type": "specification",
                "data_classification": "synthetic",
                "revisions": [
                    {
                        "revision_label": "PN-EU",
                        "filename": "pn880_eu.pdf",
                        "status": "approved",
                        "valid_from": "2025-05-01",
                        "status_effective_at": "2025-05-01T00:00:00Z",
                        "applicability": {"product_codes": ["PN-880"], "regions": ["EU"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "PN-NA",
                        "filename": "pn880_na.pdf",
                        "status": "approved",
                        "valid_from": "2025-05-01",
                        "status_effective_at": "2025-05-01T00:00:00Z",
                        "applicability": {"product_codes": ["PN-880"], "regions": ["NA"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "PN-880X-R1",
                        "filename": "pn880x_r1.pdf",
                        "status": "approved",
                        "valid_from": "2025-09-01",
                        "status_effective_at": "2025-09-01T00:00:00Z",
                        "applicability": {"product_codes": ["PN-880X"]},
                        "authority_rank": 100,
                    },
                ],
            },
            {
                "code": "TH-510",
                "title": "TH-510 Isıl İşlem Fırını Kalibrasyon Belgeleri",
                "document_type": "calibration_standard",
                "data_classification": "synthetic",
                "revisions": [
                    {
                        "revision_label": "RN-1",
                        "filename": "th510_plant_note.pdf",
                        "status": "approved",
                        "valid_from": "2026-01-10",
                        "status_effective_at": "2026-01-10T00:00:00Z",
                        "applicability": {"product_codes": ["TH-510"]},
                        "authority_rank": 100,
                    },
                    {
                        "revision_label": "STD-2",
                        "filename": "th510_corp_std.pdf",
                        "status": "approved",
                        "valid_from": "2026-02-01",
                        "status_effective_at": "2026-02-01T00:00:00Z",
                        "applicability": {"product_codes": ["TH-510"]},
                        "authority_rank": 200,
                    },
                ],
            },
        ],
    }

    (FIXTURES_DIR / "manifest_m2.json").write_text(
        json.dumps(manifest_m2, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 22 comprehensive TR/EN evaluation queries spanning native, scanned, mixed, close-SKU, authority rank, region, as_of, conflict, abstention
    base_gold = [
        json.loads(line)
        for line in (FIXTURES_DIR / "gold_m0.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Note: In M2 with OCR enabled, G08 (scanned QC-710-HD) SHOULD BE ANSWERED ("0.12", "mm", ["R3-SCANNED"])!
    for item in base_gold:
        if item["id"] == "G08":
            item["description"] = "Scanned QC-710-HD radial runout tolerance extracted via OCR (0.12 mm)"
            item["expected_status"] = "answered"
            item["expected_revisions"] = ["R3-SCANNED"]
            item["expected_numeric"] = "0.12"
            item["expected_unit"] = "mm"
            item["requires_ocr"] = True

    extra_gold = [
        {
            "id": "G11",
            "description": "Mixed PDF Page 2 scanned OCR: EL-330 current short-circuit breaking current (40 kA in EL-R2, not 31.5 kA R1 or 50 kA draft)",
            "query": "EL-330 kısa devre kesme akımı kaç kA?",
            "mode": "current",
            "scope": {"family_code": "EL-330", "product_code": "EL-330"},
            "expected_status": "answered",
            "expected_revisions": ["EL-R2"],
            "expected_substring": "40 kA",
            "requires_ocr": True,
        },
        {
            "id": "G12",
            "description": "Mixed PDF Page 1 native prose: EL-330 SF6 gas & mechanical interlock rule",
            "query": "EL-330 kesici SF6 gazı içerir mi ve mekanik kilitleme ne yapar?",
            "mode": "current",
            "scope": {"family_code": "EL-330", "product_code": "EL-330"},
            "expected_status": "answered",
            "expected_revisions": ["EL-R2"],
            "expected_substring": "SF6",
        },
        {
            "id": "G13",
            "description": "Historical as_of on EL-330 in 2025 returns EL-R1 (31.5 kA)",
            "query": "EL-330 kısa devre kesme akımı kaç kA?",
            "mode": "as_of",
            "effective_date": "2025-06-01",
            "scope": {"family_code": "EL-330", "product_code": "EL-330"},
            "expected_status": "answered",
            "expected_revisions": ["EL-R1"],
            "expected_substring": "31.5 kA",
        },
        {
            "id": "G14",
            "description": "PN-880 without region triggers needs_context (EU vs NA partition)",
            "query": "What is the PN-880 maximum supply pressure?",
            "mode": "current",
            "scope": {"family_code": "PN-880", "product_code": "PN-880"},
            "expected_status": "needs_context",
            "expected_revisions": [],
            "expected_missing_context": ["region"],
        },
        {
            "id": "G15",
            "description": "PN-880 EU region selects PN-EU (8 bar) and never leaks PN-880X (16 bar)",
            "query": "What is the PN-880 maximum supply pressure?",
            "mode": "current",
            "scope": {"family_code": "PN-880", "product_code": "PN-880", "region": "EU"},
            "expected_status": "answered",
            "expected_revisions": ["PN-EU"],
            "expected_numeric": "8",
            "expected_unit": "bar",
        },
        {
            "id": "G16",
            "description": "PN-880 NA region selects PN-NA (145 Nm breakaway torque)",
            "query": "What is the PN-880 breakaway torque?",
            "mode": "current",
            "scope": {"family_code": "PN-880", "product_code": "PN-880", "region": "NA"},
            "expected_status": "answered",
            "expected_revisions": ["PN-NA"],
            "expected_numeric": "145",
            "expected_unit": "Nm",
        },
        {
            "id": "G17",
            "description": "Exact close-SKU distinction: PN-880X returns 16 bar without requiring region",
            "query": "What is the PN-880X maximum supply pressure?",
            "mode": "current",
            "scope": {"family_code": "PN-880", "product_code": "PN-880X"},
            "expected_status": "answered",
            "expected_revisions": ["PN-880X-R1"],
            "expected_numeric": "16",
            "expected_unit": "bar",
        },
        {
            "id": "G18",
            "description": "Authority rank hierarchy: TH-510 STD-2 (rank 200, 3 C) overrides local plant note RN-1 (rank 100, 8 C)",
            "query": "TH-510 maksimum sıcaklık sapması kaç C?",
            "mode": "current",
            "scope": {"family_code": "TH-510", "product_code": "TH-510"},
            "expected_status": "answered",
            "expected_revisions": ["STD-2"],
            "expected_numeric": "3",
            "expected_unit": "C",
        },
        {
            "id": "G19",
            "description": "Authority rank + semantic query: TH-510 calibration interval in days (90 gün in STD-2)",
            "query": "TH-510 fırını kalibrasyon periyodu kaç gün?",
            "mode": "current",
            "scope": {"family_code": "TH-510", "product_code": "TH-510"},
            "expected_status": "answered",
            "expected_revisions": ["STD-2"],
            "expected_numeric": "90",
            "expected_unit": "gün",
        },
        {
            "id": "G20",
            "description": "Semantic paraphrase query (no exact table header words): pirometri ve termokupl doğrulama ne amaçla yapılır?",
            "query": "Havacılık parçaları için TH-510 kamara fırınında ısıl homojenlik ve termokupl doğrulaması nasıl düzenlenmiştir?",
            "mode": "current",
            "scope": {"family_code": "TH-510", "product_code": "TH-510"},
            "expected_status": "answered",
            "expected_revisions": ["STD-2"],
            "expected_substring": "havacılık",
        },
        {
            "id": "G21",
            "description": "AX-200B seal tightening torque exact lookup (50 Nm)",
            "query": "AX-200B salmastra sıkma torku kaç Nm?",
            "mode": "current",
            "scope": {"family_code": "AX-200", "product_code": "AX-200", "variant": "AX-200B"},
            "expected_status": "answered",
            "expected_revisions": ["R2-B"],
            "expected_numeric": "50",
            "expected_unit": "Nm",
        },
        {
            "id": "G22",
            "description": "English out-of-domain abstention test on pneumatic actuator family",
            "query": "What is the corporate employee dental insurance deductible for 2026?",
            "mode": "current",
            "scope": {"family_code": "PN-880", "product_code": "PN-880", "region": "EU"},
            "expected_status": "insufficient_evidence",
            "expected_revisions": [],
        },
    ]

    all_gold = base_gold + extra_gold
    with (FIXTURES_DIR / "gold_m2_dev.jsonl").open("w", encoding="utf-8") as f:
        for g in all_gold:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    return manifest_m2


if __name__ == "__main__":
    m = generate_m2_corpus()
    n_revs = sum(len(f["revisions"]) for f in m["families"])
    print(f"Generated M2 corpus: {len(m['families'])} families, {n_revs} PDFs in {M2_DOCS_DIR}")
