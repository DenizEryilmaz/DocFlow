"""External Benchmark 1: OCRTurk (metunlp/ocrturk) — 180 real Turkish PDF pages.

Evaluates DocFlow's parsing layer on real-world Turkish PDFs across difficulty tiers
(easy, intermediate, hard) and table-containing pages:
- BaselineDocumentParser (PyMuPDF native fast path) across all 180 pages.
- AdaptiveDocumentParser (PyMuPDF preflight -> Docling + RapidOCR escalation) on a
  stratified 30-page sample (10 easy, 10 intermediate, 10 hard) with exact timing.

Metrics (honest, normalized whitespace plain text vs human-verified ground truth .md):
- char_similarity: SequenceMatcher ratio in [0, 1] (higher is better)
- token_f1: bag-of-tokens F1 (robust to multi-column reading-order permutations)
- turkish_diacritic_recall: recall of Turkish-specific characters (çğıİöşüÇĞÖŞÜ)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from docflow.parsing.docling_adapter import AdaptiveDocumentParser, DoclingLayoutOCRAdapter
from docflow.parsing.pdf_backend import BaselineDocumentParser

OCRTURK_DATA = ROOT / "benchmarks" / "external_data" / "ocrturk" / "data"
OUT_DIR = ROOT / "benchmarks" / "runs" / "external_ocrturk"

_TR_DIACRITICS = set("çğıİöşüÇĞÖŞÜ")
_MD_STRIP_RE = re.compile(r"[#*`>|_~\[\]\(\)]+")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-zA-Z0-9çğıİöşüÇĞÖŞÜ]+")


def _clean_text(raw: str) -> str:
    # Strip markdown image links ![...](...) and markdown formatting tokens for fair text comparison
    no_imgs = re.sub(r"!\[[^\]]*\]\([^\)]*\)", " ", raw)
    no_html = re.sub(r"<[^>]+>", " ", no_imgs)
    stripped = _MD_STRIP_RE.sub(" ", no_html)
    return _WS_RE.sub(" ", stripped).strip()


def _turkish_diacritic_recall(pred: str, gt: str) -> float:
    gt_counts = Counter(ch for ch in gt if ch in _TR_DIACRITICS)
    total = sum(gt_counts.values())
    if total == 0:
        return 1.0
    pred_counts = Counter(ch for ch in pred if ch in _TR_DIACRITICS)
    matched = sum(min(cnt, pred_counts.get(ch, 0)) for ch, cnt in gt_counts.items())
    return matched / total


def _token_f1(pred: str, gt: str) -> float:
    p_toks = Counter(t.lower() for t in _TOKEN_RE.findall(pred))
    g_toks = Counter(t.lower() for t in _TOKEN_RE.findall(gt))
    if not g_toks and not p_toks:
        return 1.0
    if not g_toks or not p_toks:
        return 0.0
    overlap = sum(min(c, g_toks.get(t, 0)) for t, c in p_toks.items())
    prec = overlap / sum(p_toks.values())
    rec = overlap / sum(g_toks.values())
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def _char_similarity(pred: str, gt: str) -> float:
    if not gt and not pred:
        return 1.0
    # Cap length for SequenceMatcher speed on very long pages
    return SequenceMatcher(None, pred[:12000], gt[:12000]).ratio()


def _load_ocrturk_items() -> list[dict]:
    items = []
    for folder in sorted(OCRTURK_DATA.glob("data_*"), key=lambda p: int(p.name.split("_")[1])):
        pdf_files = list(folder.glob("*.pdf"))
        md_files = list(folder.glob("*.md"))
        if not pdf_files or not md_files:
            continue
        src_path = folder / "source.json"
        cnt_path = folder / "count_info.json"
        src_info = json.loads(src_path.read_text(encoding="utf-8-sig")) if src_path.exists() else {}
        cnt_info = json.loads(cnt_path.read_text(encoding="utf-8-sig")) if cnt_path.exists() else {}
        items.append(
            {
                "id": folder.name,
                "pdf_path": pdf_files[0],
                "gt_text": _clean_text(md_files[0].read_text(encoding="utf-8-sig", errors="replace")),
                "difficulty": str(src_info.get("difficulty", "unknown")).lower(),
                "doc_type": str(src_info.get("type", "unknown")),
                "tables": int(cnt_info.get("tables", 0)),
                "equations": int(cnt_info.get("equations", 0)),
            }
        )
    return items


def _aggregate(records: list[dict]) -> dict:
    if not records:
        return {}
    n = len(records)
    by_diff: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_diff[r["difficulty"]].append(r)
    table_recs = [r for r in records if r["tables"] > 0]
    return {
        "pages": n,
        "avg_char_similarity": round(sum(r["char_similarity"] for r in records) / n, 4),
        "avg_token_f1": round(sum(r["token_f1"] for r in records) / n, 4),
        "avg_turkish_diacritic_recall": round(sum(r["tr_diacritic_recall"] for r in records) / n, 4),
        "table_pages": len(table_recs),
        "table_pages_token_f1": (
            round(sum(r["token_f1"] for r in table_recs) / len(table_recs), 4) if table_recs else None
        ),
        "by_difficulty": {
            diff: {
                "pages": len(lst),
                "avg_char_similarity": round(sum(x["char_similarity"] for x in lst) / len(lst), 4),
                "avg_token_f1": round(sum(x["token_f1"] for x in lst) / len(lst), 4),
                "avg_turkish_diacritic_recall": round(sum(x["tr_diacritic_recall"] for x in lst) / len(lst), 4),
            }
            for diff, lst in sorted(by_diff.items())
        },
    }


def run_ocrturk(adaptive_per_tier: int = 10) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = _load_ocrturk_items()
    baseline = BaselineDocumentParser()

    # 1. Full 180-page evaluation with BaselineDocumentParser (PyMuPDF)
    t0 = time.perf_counter()
    base_records = []
    needs_ocr_count = 0
    for it in items:
        data = it["pdf_path"].read_bytes()
        elements, profiles = baseline.parse_document(
            data=data,
            mime_type="application/pdf",
            tenant_id="ext-ocrturk",
            family_id=uuid4(),
            revision_id=uuid4(),
            ingestion_run_id=uuid4(),
        )
        if any(p.needs_ocr for p in profiles):
            needs_ocr_count += 1
        pred = _clean_text(" ".join(el.raw_text for el in elements))
        base_records.append(
            {
                "id": it["id"],
                "difficulty": it["difficulty"],
                "tables": it["tables"],
                "needs_ocr": any(p.needs_ocr for p in profiles),
                "char_similarity": _char_similarity(pred, it["gt_text"]),
                "token_f1": _token_f1(pred, it["gt_text"]),
                "tr_diacritic_recall": _turkish_diacritic_recall(pred, it["gt_text"]),
            }
        )
    base_wall = round(time.perf_counter() - t0, 2)

    # 2. Stratified sample (10 per difficulty tier) with AdaptiveDocumentParser (PyMuPDF + Docling+RapidOCR)
    by_tier: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_tier[it["difficulty"]].append(it)
    sample_items: list[dict] = []
    for tier in sorted(by_tier.keys()):
        sample_items.extend(by_tier[tier][:adaptive_per_tier])

    adaptive = AdaptiveDocumentParser(
        native_parser=BaselineDocumentParser(),
        heavy_parser=DoclingLayoutOCRAdapter(do_ocr=True, do_table_structure=True),
    )
    t1 = time.perf_counter()
    adapt_records = []
    escalated_pages = 0
    for it in sample_items:
        data = it["pdf_path"].read_bytes()
        elements, _profiles, decisions = adaptive.parse_document(
            data=data,
            mime_type="application/pdf",
            tenant_id="ext-ocrturk",
            family_id=uuid4(),
            revision_id=uuid4(),
            ingestion_run_id=uuid4(),
        )
        was_escalated = any(d.chosen_tier == "docling_layout_ocr" for d in decisions)
        if was_escalated:
            escalated_pages += 1
        pred = _clean_text(" ".join(el.raw_text for el in elements))
        adapt_records.append(
            {
                "id": it["id"],
                "difficulty": it["difficulty"],
                "tables": it["tables"],
                "escalated_to_docling": was_escalated,
                "char_similarity": _char_similarity(pred, it["gt_text"]),
                "token_f1": _token_f1(pred, it["gt_text"]),
                "tr_diacritic_recall": _turkish_diacritic_recall(pred, it["gt_text"]),
            }
        )
    adapt_wall = round(time.perf_counter() - t1, 2)

    # Match baseline on exact same stratified sample for apples-to-apples comparison
    sample_ids = {it["id"] for it in sample_items}
    base_sample_records = [r for r in base_records if r["id"] in sample_ids]

    summary = {
        "dataset": "metunlp/ocrturk",
        "run_type": "real",
        "total_dataset_pages": len(items),
        "preflight_needs_ocr_pages": needs_ocr_count,
        "baseline_pymupdf_full_180": {
            "wall_sec": base_wall,
            **_aggregate(base_records),
        },
        "stratified_sample_comparison": {
            "sample_pages": len(sample_items),
            "baseline_pymupdf": _aggregate(base_sample_records),
            "adaptive_docling_ocr": {
                "wall_sec": adapt_wall,
                "escalated_pages": escalated_pages,
                "escalation_ratio": round(escalated_pages / max(1, len(sample_items)), 4),
                **_aggregate(adapt_records),
            },
        },
        "worst_5_baseline_pages": sorted(base_records, key=lambda r: r["token_f1"])[:5],
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_ocrturk(), indent=2, ensure_ascii=False))
