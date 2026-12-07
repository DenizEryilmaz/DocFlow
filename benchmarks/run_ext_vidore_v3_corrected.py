"""Stage 4B Benchmark: ViDoRe V3 Industrial with EXACT Publisher Page Mapping & BBox Accuracy.

Fixes the earlier heuristic page mapping by using the publisher's exact
`corpus_page_map.json` (5,244 rows extracted from `corpus/test-0000*-of-00005.parquet`).
Evaluates all 283 English human-verified queries on original PDFs (no pre-baked OCR):
- DocFlow BM25
- DocFlow Neural `intfloat/multilingual-e5-small` Dense (verified `query: ` / `passage: ` prefixes!)
- DocFlow Hybrid BM25 + Neural E5 RRF
Reports Hit@1, Hit@5, mean Recall@5 (standard per-query fraction of relevant pages found),
MRR@10, NDCG@5, and SEPARATES bbox count from human-annotated bbox overlap accuracy!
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
from docflow.retrieval.hybrid import HybridSearchIndex

VIDORE_DIR = ROOT / "benchmarks" / "external_data" / "vidore_v3_industrial"
OUT_DIR = ROOT / "benchmarks" / "runs" / "stage4b_vidore_v3_corrected"


def _dcg(scores: list[int]) -> float:
    return sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(scores))


def _ndcg_at_k(ranked: list[int], rel_map: dict[int, int], k: int = 5) -> float:
    actual = [rel_map.get(cid, 0) for cid in ranked[:k]]
    ideal = sorted(rel_map.values(), reverse=True)[:k]
    idcg = _dcg(ideal)
    return (_dcg(actual) / idcg) if idcg > 0 else 0.0


def _normalized_overlap(pred_bbox: BoundingBox, gt_boxes: list[dict]) -> float:
    """Compute max overlap ratio between normalized predicted PDF bbox and human-annotated image bboxes."""
    if not gt_boxes or pred_bbox.page_width <= 0 or pred_bbox.page_height <= 0:
        return 0.0
    px0 = pred_bbox.x0 / pred_bbox.page_width
    py0 = pred_bbox.y0 / pred_bbox.page_height
    px1 = pred_bbox.x1 / pred_bbox.page_width
    py1 = pred_bbox.y1 / pred_bbox.page_height
    # ViDoRe V3 renders pages at ~200 DPI (standard US Letter ~1654x2339 or 1700x2200)
    est_w = max(1700.0, max(float(b.get("x2", 0)) for b in gt_boxes))
    est_h = max(2200.0, max(float(b.get("y2", 0)) for b in gt_boxes))
    best_iou = 0.0
    for b in gt_boxes:
        gx0 = float(b.get("x1", 0)) / est_w
        gy0 = float(b.get("y1", 0)) / est_h
        gx1 = float(b.get("x2", 0)) / est_w
        gy1 = float(b.get("y2", 0)) / est_h
        ix0, iy0 = max(px0, gx0), max(py0, gy0)
        ix1, iy1 = min(px1, gx1), min(py1, gy1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        g_area = max(1e-6, (gx1 - gx0) * (gy1 - gy0))
        p_area = max(1e-6, (px1 - px0) * (py1 - py0))
        iou = inter / max(1e-6, g_area + p_area - inter)
        if iou > best_iou:
            best_iou = iou
    return best_iou


def run_vidore_corrected() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    pub_map_raw = json.loads((VIDORE_DIR / "corpus_page_map.json").read_text(encoding="utf-8"))
    # Reverse map: (doc_id, 0-based page_number_in_doc) -> corpus_id
    doc_page_to_cid: dict[tuple[str, int], int] = {
        (v["doc_id"], int(v["page_number_in_doc"])): int(k) for k, v in pub_map_raw.items()
    }

    meta_rows = pq.read_table(VIDORE_DIR / "documents_metadata" / "test-00000-of-00001.parquet").to_pylist()
    query_rows = pq.read_table(VIDORE_DIR / "queries" / "test-00000-of-00001.parquet").to_pylist()
    qrel_rows = pq.read_table(VIDORE_DIR / "qrels" / "test-00000-of-00001.parquet").to_pylist()

    en_queries = [q for q in query_rows if str(q.get("language", "")).lower() == "english"]
    qrels_by_qid: dict[int, dict[int, int]] = defaultdict(dict)
    qrel_bboxes: dict[tuple[int, int], list[dict]] = {}
    for r in qrel_rows:
        qid, cid, sc = int(r["query_id"]), int(r["corpus_id"]), int(r["score"])
        if sc > 0:
            qrels_by_qid[qid][cid] = sc
            raw_bb = r.get("bounding_boxes")
            if isinstance(raw_bb, list) and raw_bb:
                qrel_bboxes[(qid, cid)] = raw_bb

    embedder = MultilingualNeuralEmbedder(model_id="intfloat/multilingual-e5-small")
    assert embedder._uses_e5_prefix is True, "E5 query:/passage: prefix must be enabled"
    index = HybridSearchIndex(embedder=embedder)

    eligible_runs: set[UUID] = set()
    element_to_cid: dict[UUID, int] = {}
    cfg_hash = sha256_bytes(b"vidore-v3-corrected-v2")

    total_pages = 0
    low_text_pages = 0
    total_elements = 0
    total_bboxes = 0

    for row in meta_rows:
        doc_id = str(row["doc_id"])
        fn = str(row["file_name"])
        pdf_path = VIDORE_DIR / "pdfs" / fn
        fam_id, rev_id, run_id = uuid4(), uuid4(), uuid4()
        eligible_runs.add(run_id)
        run_elements: list[EvidenceElement] = []

        with fitz.open(pdf_path) as doc:
            for p_idx in range(len(doc)):
                total_pages += 1
                cid = doc_page_to_cid.get((doc_id, p_idx))
                if cid is None:
                    continue
                page = doc[p_idx]
                pw, ph = float(page.rect.width), float(page.rect.height)
                raw_txt = normalize_unicode_punctuation(page.get_text("text") or "").strip()
                if len(raw_txt) < 25:
                    low_text_pages += 1
                    continue

                blocks = [b for b in page.get_text("blocks") if len(b) >= 5 and str(b[4]).strip()]
                bbox = None
                if blocks and pw > 0 and ph > 0:
                    x0 = max(0.0, min(float(b[0]) for b in blocks))
                    y0 = max(0.0, min(float(b[1]) for b in blocks))
                    x1 = min(pw, max(float(b[2]) for b in blocks))
                    y1 = min(ph, max(float(b[3]) for b in blocks))
                    if x1 >= x0 and y1 >= y0:
                        bbox = BoundingBox(
                            x0=round(x0, 2), y0=round(y0, 2),
                            x1=round(x1, 2), y1=round(y1, 2),
                            page_width=round(pw, 2), page_height=round(ph, 2),
                            coordinate_system="pdf_points_top_left",
                        )
                        total_bboxes += 1

                raw_ids, exact_ids = extract_identifiers(raw_txt)
                el = EvidenceElement(
                    tenant_id="ext-vidore-v2",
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

    parse_and_e5_wall = round(time.perf_counter() - t0, 2)

    def _eval_mode(mode: str) -> dict:
        t_q = time.perf_counter()
        n = 0
        hit1 = hit5 = hit10 = 0
        recall5_sum = 0.0
        mrr10_sum = 0.0
        ndcg5_sum = 0.0
        bbox_ious: list[float] = []
        raw_rows: list[dict] = []

        for qrow in en_queries:
            qid = int(qrow["query_id"])
            qtext = str(qrow["query"])
            rel_map = qrels_by_qid.get(qid)
            if not rel_map:
                continue
            n += 1
            hits = index.search(
                tenant_id="ext-vidore-v2",
                eligible_run_ids=eligible_runs,
                query=qtext,
                top_k=10,
                mode=mode,  # type: ignore[arg-type]
            )
            ranked: list[int] = []
            seen: set[int] = set()
            for h in hits:
                c = element_to_cid[h.element.evidence_id]
                if c not in seen:
                    seen.add(c)
                    ranked.append(c)
                    if c in rel_map and h.element.bbox is not None and (qid, c) in qrel_bboxes:
                        bbox_ious.append(_normalized_overlap(h.element.bbox, qrel_bboxes[(qid, c)]))

            h1 = int(bool(ranked and ranked[0] in rel_map))
            h5 = int(any(c in rel_map for c in ranked[:5]))
            h10 = int(any(c in rel_map for c in ranked[:10]))
            rec5 = sum(1 for c in ranked[:5] if c in rel_map) / len(rel_map)
            mrr = 0.0
            for idx, c in enumerate(ranked[:10], start=1):
                if c in rel_map:
                    mrr = 1.0 / idx
                    break
            ndcg = _ndcg_at_k(ranked, rel_map, k=5)

            hit1 += h1
            hit5 += h5
            hit10 += h10
            recall5_sum += rec5
            mrr10_sum += mrr
            ndcg5_sum += ndcg
            raw_rows.append({"query_id": qid, "hit1": h1, "hit5": h5, "recall5": round(rec5, 4), "ndcg5": round(ndcg, 4)})

        (OUT_DIR / f"raw_{mode}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8"
        )
        return {
            "mode": mode,
            "queries": n,
            "hit_at_1": round(hit1 / max(1, n), 4),
            "hit_at_5": round(hit5 / max(1, n), 4),
            "hit_at_10": round(hit10 / max(1, n), 4),
            "mean_recall_at_5": round(recall5_sum / max(1, n), 4),
            "mrr_at_10": round(mrr10_sum / max(1, n), 4),
            "ndcg_at_5": round(ndcg5_sum / max(1, n), 4),
            "bbox_iou_evaluated_hits": len(bbox_ious),
            "mean_page_bbox_iou_vs_human": round(sum(bbox_ious) / max(1, len(bbox_ious)), 4),
            "eval_wall_sec": round(time.perf_counter() - t_q, 2),
        }

    bm25_res = _eval_mode("bm25")
    dense_res = _eval_mode("dense")
    hybrid_res = _eval_mode("hybrid")
    embedder.unload()

    summary = {
        "dataset": "vidore/vidore_v3_industrial",
        "mapping_source": "exact_publisher_corpus_parquet_mapping",
        "e5_prefixes_verified": True,
        "corpus_stats": {
            "pdf_count": len(meta_rows),
            "total_pages": total_pages,
            "low_text_pages_skipped": low_text_pages,
            "indexed_elements": total_elements,
            "generated_bbox_count": total_bboxes,
            "parse_and_e5_index_wall_sec": parse_and_e5_wall,
        },
        "retrieval_modes": {
            "docflow_bm25": bm25_res,
            "docflow_e5_dense": dense_res,
            "docflow_bm25_e5_hybrid_rrf": hybrid_res,
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_vidore_corrected(), indent=2, ensure_ascii=False))
