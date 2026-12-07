"""External Benchmark 3: ViDoRe V3 Industrial (vidore/vidore_v3_industrial).

Real-world end-to-end technical PDF retrieval benchmark using the ORIGINAL 27 PDFs
(5,244 pages, NO pre-baked OCR text) and all 283 human-verified English queries + qrels:
- Parses original PDFs with DocFlow's BaselineDocumentParser (PyMuPDF).
- Maps each PDF page to its exact ViDoRe V3 `corpus_id` (verified lexicographical page order).
- Indexes all extracted elements into DocFlow's HybridSearchIndex (both `bm25` and `hybrid`).
- Measures:
  - Page-level Recall@1, Recall@5, Recall@10, MRR@10, NDCG@5 across all 5,244 pages
  - Scanned/empty-text page ratio (pages where Docling+OCR escalation is needed)
  - Bounding-box evidence availability on retrieved relevant pages
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time
from uuid import UUID, uuid4

import fitz
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from docflow.core.canonical import extract_identifiers, normalize_unicode_punctuation, sha256_bytes
from docflow.domain.models import BoundingBox, EvidenceElement
from docflow.retrieval.embeddings import MultilingualNeuralEmbedder
from docflow.retrieval.hybrid import CharNgramHashEmbedder, HybridSearchIndex

VIDORE_DIR = ROOT / "benchmarks" / "external_data" / "vidore_v3_industrial"
OUT_DIR = ROOT / "benchmarks" / "runs" / "external_vidore_v3"


def _dcg(scores: list[int]) -> float:
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(scores))


def _ndcg_at_k(ranked_corpus_ids: list[int], qrel_scores: dict[int, int], k: int = 5) -> float:
    actual = [qrel_scores.get(cid, 0) for cid in ranked_corpus_ids[:k]]
    ideal = sorted(qrel_scores.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    if idcg <= 0:
        return 0.0
    return _dcg(actual) / idcg


def run_vidore_v3() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    meta_rows = pq.read_table(VIDORE_DIR / "documents_metadata" / "test-00000-of-00001.parquet").to_pylist()
    query_rows = pq.read_table(VIDORE_DIR / "queries" / "test-00000-of-00001.parquet").to_pylist()
    qrel_rows = pq.read_table(VIDORE_DIR / "qrels" / "test-00000-of-00001.parquet").to_pylist()

    en_queries = [q for q in query_rows if str(q.get("language", "")).lower() == "english"]
    qrels_by_qid: dict[int, dict[int, int]] = defaultdict(dict)
    for r in qrel_rows:
        qid = int(r["query_id"])
        cid = int(r["corpus_id"])
        sc = int(r["score"])
        if sc > 0:
            qrels_by_qid[qid][cid] = sc

    # Build exact (file_name, 0-based page_index) -> corpus_id mapping
    page_to_cid: dict[tuple[str, int], int] = {}
    cid_cursor = 0
    for row in meta_rows:
        fn = str(row["file_name"])
        n_pages = int(row["page_number"])
        for p_idx in sorted(range(n_pages), key=str):
            page_to_cid[(fn, p_idx)] = cid_cursor
            cid_cursor += 1

    # Parse ALL 27 original PDFs (5,244 pages) with PyMuPDF page-level extraction + bbox capture
    index = HybridSearchIndex(embedder=CharNgramHashEmbedder())
    eligible_runs: set[UUID] = set()
    element_to_cid: dict[UUID, int] = {}
    cfg_hash = sha256_bytes(b"vidore-v3-pymupdf-v1")

    total_pages_parsed = 0
    low_text_pages = 0
    total_elements = 0

    for row in meta_rows:
        fn = str(row["file_name"])
        pdf_path = VIDORE_DIR / "pdfs" / fn
        fam_id, rev_id, run_id = uuid4(), uuid4(), uuid4()
        eligible_runs.add(run_id)
        run_elements: list[EvidenceElement] = []

        with fitz.open(pdf_path) as doc:
            for p_idx in range(len(doc)):
                total_pages_parsed += 1
                cid = page_to_cid.get((fn, p_idx))
                if cid is None:
                    continue
                page = doc[p_idx]
                pw, ph = float(page.rect.width), float(page.rect.height)
                raw_txt = normalize_unicode_punctuation(page.get_text("text") or "").strip()
                if len(raw_txt) < 25:
                    low_text_pages += 1
                    continue

                # Compute content bounding box from text blocks on this page
                blocks = [b for b in page.get_text("blocks") if len(b) >= 5 and str(b[4]).strip()]
                bbox = None
                if blocks and pw > 0 and ph > 0:
                    x0 = max(0.0, min(float(b[0]) for b in blocks))
                    y0 = max(0.0, min(float(b[1]) for b in blocks))
                    x1 = min(pw, max(float(b[2]) for b in blocks))
                    y1 = min(ph, max(float(b[3]) for b in blocks))
                    if x1 >= x0 and y1 >= y0:
                        bbox = BoundingBox(
                            x0=round(x0, 2),
                            y0=round(y0, 2),
                            x1=round(x1, 2),
                            y1=round(y1, 2),
                            page_width=round(pw, 2),
                            page_height=round(ph, 2),
                            coordinate_system="pdf_points_top_left",
                        )

                raw_ids, exact_ids = extract_identifiers(raw_txt)
                el = EvidenceElement(
                    tenant_id="ext-vidore",
                    family_id=fam_id,
                    revision_id=rev_id,
                    ingestion_run_id=run_id,
                    page_number=p_idx + 1,
                    bbox=bbox,
                    section_path=[fn],
                    element_type="paragraph",
                    raw_text=raw_txt,
                    normalized_text=raw_txt.lower(),
                    identifiers_raw=raw_ids,
                    identifiers_exact=exact_ids,
                    source_hash=sha256_bytes(f"{fn}:{p_idx}".encode("utf-8")),
                    parser_name="pymupdf-page-fast",
                    parser_version="1.26.7",
                    config_hash=cfg_hash,
                )
                run_elements.append(el)
                element_to_cid[el.evidence_id] = cid
                total_elements += 1

        index.index_run(run_id, run_elements)

    parse_index_wall = round(time.perf_counter() - t0, 2)

    def _eval_mode(mode: str) -> dict:
        t_q = time.perf_counter()
        n = 0
        r1 = r5 = r10 = 0
        mrr10_sum = 0.0
        ndcg5_sum = 0.0
        bbox_present_on_hit = 0

        for qrow in en_queries:
            qid = int(qrow["query_id"])
            qtext = str(qrow["query"])
            rel_map = qrels_by_qid.get(qid)
            if not rel_map:
                continue
            n += 1
            hits = index.search(tenant_id="ext-vidore", eligible_run_ids=eligible_runs, query=qtext, top_k=10, mode=mode)  # type: ignore[arg-type]
            ranked_cids: list[int] = []
            seen: set[int] = set()
            hit_has_bbox = False
            for h in hits:
                c = element_to_cid[h.element.evidence_id]
                if c not in seen:
                    seen.add(c)
                    ranked_cids.append(c)
                    if c in rel_map and h.element.bbox is not None:
                        hit_has_bbox = True

            if ranked_cids and ranked_cids[0] in rel_map:
                r1 += 1
            if any(c in rel_map for c in ranked_cids[:5]):
                r5 += 1
            if any(c in rel_map for c in ranked_cids[:10]):
                r10 += 1
                if hit_has_bbox:
                    bbox_present_on_hit += 1
            for rank_idx, c in enumerate(ranked_cids[:10], start=1):
                if c in rel_map:
                    mrr10_sum += 1.0 / rank_idx
                    break
            ndcg5_sum += _ndcg_at_k(ranked_cids, rel_map, k=5)

        return {
            "mode": mode,
            "queries": n,
            "recall_at_1": round(r1 / max(1, n), 4),
            "recall_at_5": round(r5 / max(1, n), 4),
            "recall_at_10": round(r10 / max(1, n), 4),
            "mrr_at_10": round(mrr10_sum / max(1, n), 4),
            "ndcg_at_5": round(ndcg5_sum / max(1, n), 4),
            "bbox_anchored_hit_rate": round(bbox_present_on_hit / max(1, r10), 4),
            "eval_wall_sec": round(time.perf_counter() - t_q, 2),
        }

    bm25_metrics = _eval_mode("bm25")
    hybrid_hash_metrics = _eval_mode("hybrid")

    # Also evaluate real RTX 5060 neural multilingual-e5-small dense + BM25 hybrid RRF
    t_neu = time.perf_counter()
    neural_embedder = MultilingualNeuralEmbedder(model_id="intfloat/multilingual-e5-small")
    neural_index = HybridSearchIndex(embedder=neural_embedder)
    for rid in eligible_runs:
        els = [entry.element for entry in index._by_run[rid]]
        neural_index.index_run(rid, els)
    neural_index_wall = round(time.perf_counter() - t_neu, 2)

    # Swap index temporarily to evaluate neural dense and neural hybrid RRF
    orig_index = index
    index = neural_index
    neural_dense_metrics = _eval_mode("dense")
    neural_hybrid_metrics = _eval_mode("hybrid")
    neural_embedder.unload()
    index = orig_index

    summary = {
        "dataset": "vidore/vidore_v3_industrial",
        "run_type": "real_original_pdfs_no_prebaked_ocr",
        "corpus_stats": {
            "pdf_count": len(meta_rows),
            "total_pages_parsed": total_pages_parsed,
            "low_text_or_scanned_pages_skipped_by_fast_path": low_text_pages,
            "low_text_page_ratio": round(low_text_pages / max(1, total_pages_parsed), 4),
            "indexed_page_elements": total_elements,
            "parse_and_index_wall_sec": parse_index_wall,
            "neural_e5_index_wall_sec": neural_index_wall,
        },
        "retrieval_modes": {
            "docflow_bm25": bm25_metrics,
            "docflow_hybrid_bm25_hash_baseline": hybrid_hash_metrics,
            "docflow_neural_e5_dense": neural_dense_metrics,
            "docflow_hybrid_bm25_neural_e5_rrf": neural_hybrid_metrics,
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_vidore_v3(), indent=2, ensure_ascii=False))
