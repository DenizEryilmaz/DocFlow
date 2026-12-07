"""Stage 4A Benchmark: 3-Way Parser Comparison on Fixed OCRTurk + Scanned/Mixed Sample.

Runs ALL THREE parsing paths on the EXACT SAME fixed 20-page sample
(18 real OCRTurk Turkish PDF pages: 6 easy, 6 intermediate, 6 hard + 2 scanned/mixed M2 PDFs):
1. `fast`     (PyMuPDF native)
2. `docling`  (Direct Docling layout + TableFormer + RapidOCR)
3. `adaptive` (DocFlow AdaptiveDocumentParser with upgraded complex-layout/OCR routing)

Saves raw per-page JSONL + aggregated summary (token F1, char sim / reading-order proxy,
Turkish diacritic recall, table-cell context count, escalation ratio, wall time, peak RSS).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
import time
import tracemalloc
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from docflow.parsing.docling_adapter import AdaptiveDocumentParser, DoclingLayoutOCRAdapter
from docflow.parsing.pdf_backend import BaselineDocumentParser

OCRTURK_DATA = ROOT / "benchmarks" / "external_data" / "ocrturk" / "data"
M2_CORPUS = ROOT / "fixtures" / "corpus_m2"
OUT_DIR = ROOT / "benchmarks" / "runs" / "stage4a_ocrturk_3way"

_TR_DIACRITICS = set("çğıİöşüÇĞÖŞÜ")
_MD_STRIP_RE = re.compile(r"[#*`>|_~\[\]\(\)]+")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9çğıİöşüÇĞÖŞÜ]+")


def _clean_text(raw: str) -> str:
    no_imgs = re.sub(r"!\[[^\]]*\]\([^\)]*\)", " ", raw)
    no_html = re.sub(r"<[^>]+>", " ", no_imgs)
    stripped = _MD_STRIP_RE.sub(" ", no_html)
    return _WS_RE.sub(" ", stripped).strip()


def _tr_recall(pred: str, gt: str) -> float:
    gt_c = Counter(ch for ch in gt if ch in _TR_DIACRITICS)
    tot = sum(gt_c.values())
    if tot == 0:
        return 1.0
    p_c = Counter(ch for ch in pred if ch in _TR_DIACRITICS)
    return sum(min(v, p_c.get(k, 0)) for k, v in gt_c.items()) / tot


def _token_f1(pred: str, gt: str) -> float:
    p = Counter(t.lower() for t in _TOKEN_RE.findall(pred))
    g = Counter(t.lower() for t in _TOKEN_RE.findall(gt))
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    ov = sum(min(c, g.get(t, 0)) for t, c in p.items())
    pr, rc = ov / sum(p.values()), ov / sum(g.values())
    return (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0


def _char_sim(pred: str, gt: str) -> float:
    return SequenceMatcher(None, pred[:12000], gt[:12000]).ratio()


def _load_fixed_sample() -> list[dict]:
    by_tier: dict[str, list[dict]] = defaultdict(list)
    for folder in sorted(OCRTURK_DATA.glob("data_*"), key=lambda p: int(p.name.split("_")[1])):
        pdfs = list(folder.glob("*.pdf"))
        mds = list(folder.glob("*.md"))
        if not pdfs or not mds:
            continue
        src_info = json.loads((folder / "source.json").read_text(encoding="utf-8-sig")) if (folder / "source.json").exists() else {}
        cnt_info = json.loads((folder / "count_info.json").read_text(encoding="utf-8-sig")) if (folder / "count_info.json").exists() else {}
        diff = str(src_info.get("difficulty", "unknown")).lower()
        by_tier[diff].append(
            {
                "id": folder.name,
                "source_set": "ocrturk",
                "pdf_path": pdfs[0],
                "gt_text": _clean_text(mds[0].read_text(encoding="utf-8-sig", errors="replace")),
                "difficulty": diff,
                "tables": int(cnt_info.get("tables", 0)),
            }
        )

    # Fixed deterministic stratified sample: 6 easy, 6 intermediate, 6 hard (preferring table pages first)
    sample: list[dict] = []
    for tier in ("easy", "intermediate", "hard"):
        tier_sorted = sorted(by_tier[tier], key=lambda x: (-x["tables"], x["id"]))
        sample.extend(tier_sorted[:6])

    # Add 1 real scanned PDF from M2 corpus to explicitly test OCR escalation
    scanned_pdf = M2_CORPUS / "qc710_r3_hd_scanned.pdf"
    if scanned_pdf.is_file():
        sample.append(
            {
                "id": "m2_qc710_scanned",
                "source_set": "m2_scanned",
                "pdf_path": scanned_pdf,
                "gt_text": _clean_text(
                    "QC-710 Heavy-Duty Rotor Inspection Sheet Revision R3-SCANNED Variant QC-710-HD "
                    "Valid 2026-07-01 SECTION 1 Dimensional Tolerances QC-710-HD Radial Runout Tolerance 0.12 mm "
                    "QC-710-HD Ultrasonic Probe Frequency 10 MHz"
                ),
                "difficulty": "scanned",
                "tables": 0,
            }
        )
    return sample


def run_3way() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sample = _load_fixed_sample()

    native = BaselineDocumentParser()
    docling = DoclingLayoutOCRAdapter(do_ocr=True, do_table_structure=True)
    adaptive = AdaptiveDocumentParser(native_parser=native, heavy_parser=docling)

    def _run_path(name: str) -> dict:
        tracemalloc.start()
        t0 = time.perf_counter()
        rows: list[dict] = []
        escalated = 0
        for it in sample:
            data = it["pdf_path"].read_bytes()
            t_doc = time.perf_counter()
            if name == "fast":
                els, _ = native.parse_document(
                    data=data, mime_type="application/pdf", tenant_id="b4a",
                    family_id=uuid4(), revision_id=uuid4(), ingestion_run_id=uuid4(),
                )
                was_esc = False
            elif name == "docling":
                els = docling.parse_document(
                    data=data, mime_type="application/pdf", tenant_id="b4a",
                    family_id=uuid4(), revision_id=uuid4(), ingestion_run_id=uuid4(),
                )
                was_esc = True
            else:
                els, _, decs = adaptive.parse_document(
                    data=data, mime_type="application/pdf", tenant_id="b4a",
                    family_id=uuid4(), revision_id=uuid4(), ingestion_run_id=uuid4(),
                )
                was_esc = any(d.chosen_tier == "docling_layout_ocr" for d in decs)
            if was_esc:
                escalated += 1

            pred = _clean_text(" ".join(e.raw_text for e in els))
            table_cells_with_ctx = sum(
                1 for e in els if e.table_cell is not None and (e.table_cell.row_headers or e.table_cell.col_headers)
            )
            rows.append(
                {
                    "id": it["id"],
                    "difficulty": it["difficulty"],
                    "tables": it["tables"],
                    "escalated": was_esc,
                    "sec": round(time.perf_counter() - t_doc, 3),
                    "elements": len(els),
                    "bbox_count": sum(1 for e in els if e.bbox is not None),
                    "table_cells_with_context": table_cells_with_ctx,
                    "token_f1": round(_token_f1(pred, it["gt_text"]), 4),
                    "char_similarity": round(_char_sim(pred, it["gt_text"]), 4),
                    "tr_diacritic_recall": round(_tr_recall(pred, it["gt_text"]), 4),
                }
            )
        wall = round(time.perf_counter() - t0, 2)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        (OUT_DIR / f"raw_{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            encoding="utf-8",
        )

        by_d: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_d[r["difficulty"]].append(r)
        n = len(rows)
        return {
            "path": name,
            "pages": n,
            "wall_sec": wall,
            "sec_per_page": round(wall / max(1, n), 3),
            "peak_py_mem_mb": round(peak_bytes / (1024 * 1024), 2),
            "escalated_pages": escalated,
            "escalation_ratio": round(escalated / max(1, n), 4),
            "avg_token_f1": round(sum(r["token_f1"] for r in rows) / n, 4),
            "avg_char_similarity": round(sum(r["char_similarity"] for r in rows) / n, 4),
            "avg_tr_diacritic_recall": round(sum(r["tr_diacritic_recall"] for r in rows) / n, 4),
            "total_table_cells_with_context": sum(r["table_cells_with_context"] for r in rows),
            "by_difficulty": {
                d: {
                    "pages": len(lst),
                    "avg_token_f1": round(sum(x["token_f1"] for x in lst) / len(lst), 4),
                    "avg_char_similarity": round(sum(x["char_similarity"] for x in lst) / len(lst), 4),
                    "avg_tr_diacritic_recall": round(sum(x["tr_diacritic_recall"] for x in lst) / len(lst), 4),
                }
                for d, lst in sorted(by_d.items())
            },
        }

    summary = {
        "benchmark": "stage4a_ocrturk_3way_fixed_sample",
        "run_type": "real",
        "sample_ids": [it["id"] for it in sample],
        "paths": {
            "fast_pymupdf": _run_path("fast"),
            "direct_docling": _run_path("docling"),
            "adaptive_router": _run_path("adaptive"),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_3way(), indent=2, ensure_ascii=False))
