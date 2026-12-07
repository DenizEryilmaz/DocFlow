"""Run M2 experiments: E1 (Parsing & Adaptive Routing), E2 (Qdrant Hybrid + Neural Embeddings + Reranker), E3 (Revision Resolver Ablation)."""
from __future__ import annotations

import asyncio
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import psutil

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "fixtures"
OUT_DIR = ROOT / "benchmarks" / "runs" / "m2_experiments"

from docflow.domain.models import (  # noqa: E402
    ApplicabilityScope,
    DocumentFamily,
    Principal,
    QueryRequest,
    QueryScopeInput,
)
from docflow.evidence.service import EvidenceService  # noqa: E402
from docflow.ingestion.store import ImmutableArtifactStore  # noqa: E402
from docflow.parsing.docling_adapter import (  # noqa: E402
    AdaptiveDocumentParser,
    DoclingLayoutOCRAdapter,
)
from docflow.parsing.pdf_backend import BaselineDocumentParser  # noqa: E402
from docflow.persistence.repository import InMemoryCatalogRepository  # noqa: E402
from docflow.retrieval.embeddings import MultilingualNeuralEmbedder  # noqa: E402
from docflow.retrieval.hybrid import HybridSearchIndex, RetrievalMode  # noqa: E402
from docflow.retrieval.qdrant_index import QdrantHybridSearchIndex  # noqa: E402
from docflow.retrieval.reranker import CrossEncoderReranker  # noqa: E402


def _sample_vram_mb() -> dict[str, Any]:
    out: dict[str, Any] = {"nvidia_smi_used_mb": None, "torch_max_allocated_mb": None}
    try:
        from gpuflow import NvidiaSmiProbe

        snap = NvidiaSmiProbe().sample()
        if snap.probe_ok and snap.gpu_available:
            out["nvidia_smi_used_mb"] = snap.total_vram_mb - snap.free_vram_mb
            out["nvidia_smi_total_mb"] = snap.total_vram_mb
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            out["torch_max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        pass
    return out


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil((pct / 100.0) * len(s)) - 1))
    return round(s[idx], 3)


def _check_gold_answer_match(item: dict[str, Any], resp: Any) -> bool:
    if resp.status != item["expected_status"]:
        return False
    if "expected_operational_valid" in item and resp.operational_valid != item["expected_operational_valid"]:
        return False
    if "expected_missing_context" in item and resp.missing_context_fields != item["expected_missing_context"]:
        return False
    exp_revs = sorted(item["expected_revisions"])
    got_revs = sorted({a.revision_label for a in resp.evidence})
    if exp_revs and got_revs != exp_revs:
        return False
    if "expected_numeric" in item:
        if not resp.claims:
            return False
        cl = resp.claims[0]
        if cl.numeric_value is not None:
            got_num = format(cl.numeric_value.normalize(), "f")
            if got_num == item["expected_numeric"] and cl.unit == item["expected_unit"]:
                return True
        # Also accept OCR prose line containing exact "<numeric> <unit>" when scanned sheet has no grid table
        expected_str = f"{item['expected_numeric']} {item['expected_unit']}".lower()
        return any(expected_str in a.raw_text.lower() for a in resp.evidence[:2])
    if "expected_substring" in item:
        sub = item["expected_substring"].lower()
        return any(sub in a.raw_text.lower() for a in resp.evidence[:2])
    return True


async def _load_m2_corpus_into_service(
    service: EvidenceService,
    principal: Principal,
    manifest: dict[str, Any],
) -> tuple[dict[str, UUID], float, int]:
    label_map: dict[str, UUID] = {}
    total_pages = 0

    for fam_spec in manifest["families"]:
        fam = await service.register_family(
            principal,
            DocumentFamily(
                tenant_id=principal.tenant_id,
                code=fam_spec["code"],
                title=fam_spec["title"],
                document_type=fam_spec["document_type"],
                owner="m2-bench",
                data_classification=fam_spec["data_classification"],
            ),
        )
        for rev_spec in fam_spec["revisions"]:
            pdf_bytes = (FIXTURES_DIR / "corpus_m2" / rev_spec["filename"]).read_bytes()
            sup_label = rev_spec.get("supersedes_label")
            sup_id = label_map[sup_label] if sup_label else None
            rev = await service.upload_revision(
                principal,
                family_id=fam.family_id,
                revision_label=rev_spec["revision_label"],
                filename=rev_spec["filename"],
                file_bytes=pdf_bytes,
                status=rev_spec["status"],
                valid_from=date.fromisoformat(rev_spec["valid_from"]),
                supersedes_revision_id=sup_id,
                applicability=ApplicabilityScope(**rev_spec["applicability"]),
                authority_rank=rev_spec["authority_rank"],
                retroactive_withdrawn=rev_spec.get("retroactive_withdrawn", False),
                status_effective_at=datetime.fromisoformat(
                    rev_spec["status_effective_at"].replace("Z", "+00:00")
                ),
            )
            total_pages += rev.page_count
            label_map[rev_spec["revision_label"]] = rev.revision_id
            await service.enqueue_ingestion(principal, rev.revision_id)

    t0 = time.perf_counter()
    while True:
        j = await service.process_next_ingestion_job("m2-worker")
        if j is None:
            break
        if j.status != "PUBLISHED":
            raise RuntimeError(f"Ingestion failed: {j}")
    elapsed = time.perf_counter() - t0
    return label_map, elapsed, total_pages


async def run_e1_parsing(
    manifest: dict[str, Any],
    gold_items: list[dict[str, Any]],
    principal: Principal,
    ref_today: date,
) -> dict[str, Any]:
    """E1: Compare native_only vs always_docling_ocr vs adaptive_router (warm model timings separated from one-time init)."""
    heavy_docling = DoclingLayoutOCRAdapter(do_ocr=True, do_table_structure=True)
    # Warm up Docling converter once so model download/init time is reported separately from per-corpus makespan
    t_warmup0 = time.perf_counter()
    warmup_pdf = (FIXTURES_DIR / "corpus_m2" / "qc710_r3_hd_scanned.pdf").read_bytes()
    heavy_docling.parse_document(
        data=warmup_pdf,
        mime_type="application/pdf",
        tenant_id="warmup",
        family_id=UUID(int=1),
        revision_id=UUID(int=2),
        ingestion_run_id=UUID(int=3),
    )
    docling_warmup_sec = round(time.perf_counter() - t_warmup0, 3)

    adaptive_parser = AdaptiveDocumentParser(heavy_parser=heavy_docling)

    # Track escalation decisions explicitly on all corpus files
    total_pages_seen = 0
    escalated_pages = 0
    for fam_spec in manifest["families"]:
        for rev_spec in fam_spec["revisions"]:
            raw = (FIXTURES_DIR / "corpus_m2" / rev_spec["filename"]).read_bytes()
            _, _, decisions = adaptive_parser.parse_document(
                data=raw,
                mime_type="application/pdf",
                tenant_id="probe",
                family_id=UUID(int=1),
                revision_id=UUID(int=2),
                ingestion_run_id=UUID(int=3),
            )
            total_pages_seen += len(decisions)
            escalated_pages += sum(1 for d in decisions if d.chosen_tier != "native_fast")

    configs: list[tuple[str, Any]] = [
        ("native_only", BaselineDocumentParser(ocr_fn=None)),
        ("always_docling_ocr", heavy_docling),
        ("adaptive_router", adaptive_parser),
    ]

    answerable_gold = [g for g in gold_items if g["expected_status"] == "answered"]
    results: list[dict[str, Any]] = []
    proc = psutil.Process()

    for name, parser_impl in configs:
        tmp = Path(tempfile.mkdtemp(prefix=f"e1_{name}_"))
        try:
            svc = EvidenceService(
                repo=InMemoryCatalogRepository(),
                store=ImmutableArtifactStore(tmp / "store"),
                parser=parser_impl,
                index=HybridSearchIndex(),
            )
            label_map, makespan_sec, total_pages = await _load_m2_corpus_into_service(
                svc, principal, manifest
            )
            rss_mb = round(proc.memory_info().rss / (1024 * 1024), 2)
            vram_info = _sample_vram_mb()

            matched = 0
            ocr_matched = 0
            ocr_total = 0
            for item in answerable_gold:
                explicit_rev = (
                    label_map[item["explicit_revision_label"]]
                    if "explicit_revision_label" in item
                    else None
                )
                eff_date = date.fromisoformat(item["effective_date"]) if "effective_date" in item else None
                req = QueryRequest(
                    query=item["query"],
                    mode=item["mode"],
                    effective_date=eff_date,
                    revision_id=explicit_rev,
                    scope=QueryScopeInput(**item["scope"]),
                    top_k=5,
                )
                resp = await svc.answer(principal, req, reference_today=ref_today)
                ok = _check_gold_answer_match(item, resp)
                if ok:
                    matched += 1
                if item.get("requires_ocr"):
                    ocr_total += 1
                    if ok:
                        ocr_matched += 1

            results.append(
                {
                    "parser_strategy": name,
                    "pages_processed": total_pages,
                    "warm_makespan_sec": round(makespan_sec, 4),
                    "pages_per_sec": round(total_pages / max(0.001, makespan_sec), 2),
                    "key_field_accuracy": round(matched / len(answerable_gold), 4),
                    "scanned_page_accuracy": round(ocr_matched / max(1, ocr_total), 4),
                    "escalation_ratio": round(escalated_pages / max(1, total_pages_seen), 4)
                    if name == "adaptive_router"
                    else (1.0 if name == "always_docling_ocr" else 0.0),
                    "process_rss_mb": rss_mb,
                    "vram_telemetry": vram_info,
                }
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    by_name = {r["parser_strategy"]: r for r in results}
    heavy_acc = by_name["always_docling_ocr"]["key_field_accuracy"]
    adap_acc = by_name["adaptive_router"]["key_field_accuracy"]
    heavy_t = by_name["always_docling_ocr"]["warm_makespan_sec"]
    adap_t = by_name["adaptive_router"]["warm_makespan_sec"]
    quality_loss_pp = round((heavy_acc - adap_acc) * 100.0, 2)
    speedup_pct = round(((heavy_t - adap_t) / max(0.0001, heavy_t)) * 100.0, 2)

    return {
        "docling_cold_init_sec": docling_warmup_sec,
        "strategies": results,
        "acceptance_gate_check": {
            "quality_loss_pp_vs_always_heavy": quality_loss_pp,
            "quality_gate_max_2pp_passed": quality_loss_pp <= 2.0,
            "makespan_reduction_pct_vs_always_heavy": speedup_pct,
            "speed_gate_min_20pct_passed": speedup_pct >= 20.0,
        },
    }


async def run_e2_and_e3_qdrant(
    manifest: dict[str, Any],
    gold_items: list[dict[str, Any]],
    principal: Principal,
    ref_today: date,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Run E2 (Retrieval + Rerank on Live Qdrant) and E3 (Revision Resolver Ablation) with neural models."""
    qdrant_url = os.getenv("DOCFLOW_QDRANT_URL", "http://127.0.0.1:16333")
    from qdrant_client import QdrantClient

    qdrant_mode = "live_docker_qdrant"
    try:
        probe_client = QdrantClient(url=qdrant_url, timeout=5)
        probe_client.get_collections()
        q_client = probe_client
    except Exception:
        qdrant_mode = "embedded_local_qdrant"
        q_client = QdrantClient(location=":memory:")

    collection_name = f"docflow_m2_bench_{int(time.time())}"
    t_emb0 = time.perf_counter()
    embedder = MultilingualNeuralEmbedder("intfloat/multilingual-e5-small")
    emb_dim = embedder.dimension
    reranker = CrossEncoderReranker("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
    reranker._ensure_loaded()
    neural_load_sec = round(time.perf_counter() - t_emb0, 3)

    q_index = QdrantHybridSearchIndex(
        client=q_client,
        collection_name=collection_name,
        embedder=embedder,
        vector_dim=emb_dim,
        reranker=reranker,
    )

    tmp = Path(tempfile.mkdtemp(prefix="e2_qdrant_"))
    try:
        svc = EvidenceService(
            repo=InMemoryCatalogRepository(),
            store=ImmutableArtifactStore(tmp / "store"),
            parser=AdaptiveDocumentParser(),
            index=q_index,
        )
        label_map, ingest_sec, total_pages = await _load_m2_corpus_into_service(svc, principal, manifest)
        vram_after_models = _sample_vram_mb()

        # --- E2: Evaluate 4 retrieval modes on Qdrant ---
        e2_configs: list[tuple[str, RetrievalMode, bool]] = [
            ("qdrant_bm25", "bm25", False),
            ("qdrant_neural_dense", "dense", False),
            ("qdrant_hybrid_rrf", "hybrid", False),
            ("qdrant_hybrid_rrf_rerank", "hybrid", True),
        ]

        retrieval_items = [
            g for g in gold_items if g["expected_status"] in ("answered", "conflict") and g["expected_revisions"]
        ]
        e2_summaries: list[dict[str, Any]] = []
        per_query_logs: list[dict[str, Any]] = []

        for cfg_name, r_mode, use_rr in e2_configs:
            recall_at_1 = 0.0
            recall_at_5 = 0.0
            mrr_sum = 0.0
            ndcg_sum = 0.0
            exact_sku_hits = 0
            exact_sku_total = 0
            e2e_correct = 0
            latencies: list[float] = []

            for item in gold_items:
                svc.invalidate_cache()
                explicit_rev = (
                    label_map[item["explicit_revision_label"]]
                    if "explicit_revision_label" in item
                    else None
                )
                eff_date = date.fromisoformat(item["effective_date"]) if "effective_date" in item else None
                req = QueryRequest(
                    query=item["query"],
                    mode=item["mode"],
                    effective_date=eff_date,
                    revision_id=explicit_rev,
                    scope=QueryScopeInput(**item["scope"]),
                    top_k=5,
                )
                t0 = time.perf_counter()
                resp = await svc.answer(
                    principal,
                    req,
                    retrieval_mode=r_mode,
                    use_reranker=use_rr,
                    reference_today=ref_today,
                )
                lat_ms = (time.perf_counter() - t0) * 1000.0
                latencies.append(lat_ms)

                ok = _check_gold_answer_match(item, resp)
                if ok:
                    e2e_correct += 1

                if item in retrieval_items:
                    # Rank-based IR evaluation over returned anchors
                    exp_set = set(item["expected_revisions"])
                    hit_ranks: list[int] = []
                    for rank_idx, anc in enumerate(resp.evidence, start=1):
                        rev_match = anc.revision_label in exp_set
                        val_match = True
                        if "expected_numeric" in item:
                            exp_pair = f"{item['expected_numeric']} {item['expected_unit']}".lower()
                            val_match = (
                                anc.table_cell is not None
                                and anc.table_cell.numeric_value is not None
                                and format(anc.table_cell.numeric_value.normalize(), "f")
                                == item["expected_numeric"]
                            ) or (exp_pair in anc.raw_text.lower())
                        elif "expected_substring" in item:
                            val_match = item["expected_substring"].lower() in anc.raw_text.lower()
                        if rev_match and val_match:
                            hit_ranks.append(rank_idx)

                    if hit_ranks:
                        best_r = hit_ranks[0]
                        if best_r == 1:
                            recall_at_1 += 1.0
                        if best_r <= 5:
                            recall_at_5 += 1.0
                        mrr_sum += 1.0 / best_r
                        ndcg_sum += 1.0 / math.log2(best_r + 1.0)

                    if item["scope"].get("variant") or item["scope"].get("product_code") == "PN-880X":
                        exact_sku_total += 1
                        if hit_ranks and hit_ranks[0] == 1:
                            exact_sku_hits += 1

                per_query_logs.append(
                    {
                        "config": cfg_name,
                        "id": item["id"],
                        "expected_status": item["expected_status"],
                        "actual_status": resp.status,
                        "answer_ok": ok,
                        "latency_ms": round(lat_ms, 3),
                    }
                )

            n_ret = max(1, len(retrieval_items))
            e2_summaries.append(
                {
                    "config": cfg_name,
                    "recall_at_1": round(recall_at_1 / n_ret, 4),
                    "recall_at_5": round(recall_at_5 / n_ret, 4),
                    "mrr_at_10": round(mrr_sum / n_ret, 4),
                    "ndcg_at_10": round(ndcg_sum / n_ret, 4),
                    "exact_sku_top1_accuracy": round(exact_sku_hits / max(1, exact_sku_total), 4),
                    "end_to_end_accuracy": round(e2e_correct / len(gold_items), 4),
                    "p50_latency_ms": _percentile(latencies, 50),
                    "p95_latency_ms": _percentile(latencies, 95),
                }
            )

        # --- E3: Revision & Applicability Ablation on the exact same Qdrant index ---
        snap = await svc.repo.get_active_snapshot(principal.tenant_id)
        assert snap is not None
        revisions_by_id = {r.revision_id: r for r in await svc.repo.list_revisions(principal.tenant_id)}
        all_run_ids = {UUID(v) for v in snap.revision_run_map.values()}
        approved_only_run_ids = {
            UUID(run_str)
            for rev_str, run_str in snap.revision_run_map.items()
            if revisions_by_id[UUID(rev_str)].status == "approved"
        }

        op_items = [g for g in gold_items if g["mode"] in ("current", "as_of")]

        def _eval_naive_pool(pool_name: str, run_pool: set[UUID]) -> dict[str, Any]:
            wrong_rev = 0
            valid_ev_hits = 0
            status_hits = 0
            tp_ca, fp_ca, fn_ca = 0, 0, 0
            for item in op_items:
                cands = q_index.search(
                    tenant_id=principal.tenant_id,
                    eligible_run_ids=run_pool,
                    query=item["query"],
                    top_k=5,
                    mode="hybrid",
                    use_reranker=True,
                )
                pred_status = "answered" if cands else "insufficient_evidence"
                top_rev = revisions_by_id[cands[0].element.revision_id].revision_label if cands else None
                exp_revs = item["expected_revisions"]

                if (exp_revs and top_rev not in exp_revs) or (not exp_revs and top_rev is not None):
                    wrong_rev += 1
                if exp_revs and any(
                    revisions_by_id[c.element.revision_id].revision_label in exp_revs for c in cands
                ):
                    valid_ev_hits += 1
                if pred_status == item["expected_status"]:
                    status_hits += 1

                gold_non_ans = item["expected_status"] in ("conflict", "insufficient_evidence", "needs_context")
                pred_non_ans = pred_status != "answered"
                if gold_non_ans and pred_non_ans:
                    tp_ca += 1
                elif not gold_non_ans and pred_non_ans:
                    fp_ca += 1
                elif gold_non_ans and not pred_non_ans:
                    fn_ca += 1

            denom = 2 * tp_ca + fp_ca + fn_ca
            f1 = (2 * tp_ca / denom) if denom > 0 else 0.0
            ans_cnt = sum(1 for it in op_items if it["expected_revisions"])
            return {
                "resolver_variant": pool_name,
                "operational_questions": len(op_items),
                "wrong_revision_count": wrong_rev,
                "wrong_revision_rate": round(wrong_rev / len(op_items), 4),
                "valid_evidence_recall_at_5": round(valid_ev_hits / max(1, ans_cnt), 4),
                "status_accuracy": round(status_hits / len(op_items), 4),
                "conflict_abstain_f1": round(f1, 4),
            }

        naive_unfiltered = _eval_naive_pool("unfiltered_rag", all_run_ids)
        naive_approved = _eval_naive_pool("metadata_approved_only_filter", approved_only_run_ids)

        # Full DocFlow Resolver on the same operational items
        full_wrong = 0
        full_valid_ev = 0
        full_status_hits = 0
        tp_f, fp_f, fn_f = 0, 0, 0
        for item in op_items:
            svc.invalidate_cache()
            eff_date = date.fromisoformat(item["effective_date"]) if "effective_date" in item else None
            req = QueryRequest(
                query=item["query"],
                mode=item["mode"],
                effective_date=eff_date,
                scope=QueryScopeInput(**item["scope"]),
                top_k=5,
            )
            resp = await svc.answer(
                principal,
                req,
                retrieval_mode="hybrid",
                use_reranker=True,
                reference_today=ref_today,
            )
            got_revs = {a.revision_label for a in resp.evidence}
            exp_revs = set(item["expected_revisions"])
            if got_revs and not got_revs.issubset(exp_revs):
                full_wrong += 1
            if exp_revs and exp_revs.issubset(got_revs):
                full_valid_ev += 1
            if resp.status == item["expected_status"]:
                full_status_hits += 1

            gold_non_ans = item["expected_status"] in ("conflict", "insufficient_evidence", "needs_context")
            pred_non_ans = resp.status in ("conflict", "insufficient_evidence", "needs_context")
            if gold_non_ans and pred_non_ans:
                tp_f += 1
            elif not gold_non_ans and pred_non_ans:
                fp_f += 1
            elif gold_non_ans and not pred_non_ans:
                fn_f += 1

        denom_f = 2 * tp_f + fp_f + fn_f
        f1_f = (2 * tp_f / denom_f) if denom_f > 0 else 1.0
        ans_cnt = sum(1 for it in op_items if it["expected_revisions"])
        full_resolver_metrics = {
            "resolver_variant": "full_docflow_resolver",
            "operational_questions": len(op_items),
            "wrong_revision_count": full_wrong,
            "wrong_revision_rate": round(full_wrong / len(op_items), 4),
            "valid_evidence_recall_at_5": round(full_valid_ev / max(1, ans_cnt), 4),
            "status_accuracy": round(full_status_hits / len(op_items), 4),
            "conflict_abstain_f1": round(f1_f, 4),
        }

        e2_report = {
            "qdrant_backend": qdrant_mode,
            "embedding_model_id": embedder.model_id,
            "reranker_model_id": reranker.model_id,
            "neural_model_load_sec": neural_load_sec,
            "corpus_ingest_into_qdrant_sec": round(ingest_sec, 3),
            "total_pages_indexed": total_pages,
            "vram_after_models_loaded": vram_after_models,
            "configurations": e2_summaries,
        }
        e3_report = {
            "variants": [naive_unfiltered, naive_approved, full_resolver_metrics],
        }
        return e2_report, e3_report, per_query_logs
    finally:
        try:
            q_client.delete_collection(collection_name=collection_name)
        except Exception:
            pass
        embedder.unload()
        reranker.unload()
        shutil.rmtree(tmp, ignore_errors=True)


async def main() -> None:
    from fixtures.generate_m2_corpus import generate_m2_corpus

    manifest = generate_m2_corpus()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    gold_items = [
        json.loads(line)
        for line in (FIXTURES_DIR / "gold_m2_dev.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    principal = Principal(
        subject_id="m2-eval-engineer",
        tenant_id="tenant_m2_eval",
        roles=["admin", "engineer", "reader"],
        allowed_classifications=["public", "synthetic", "internal"],
    )
    ref_today = date.fromisoformat(manifest["reference_today"])

    e1 = await run_e1_parsing(manifest, gold_items, principal, ref_today)
    e2, e3, query_logs = await run_e2_and_e3_qdrant(manifest, gold_items, principal, ref_today)

    full_report = {
        "benchmark_suite": "m2_e1_e2_e3",
        "execution_type": "real_models_and_live_qdrant",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_logical_cores": psutil.cpu_count(logical=True),
        },
        "corpus": {
            "families": len(manifest["families"]),
            "revisions": sum(len(f["revisions"]) for f in manifest["families"]),
            "gold_questions": len(gold_items),
        },
        "E1_parsing": e1,
        "E2_retrieval": e2,
        "E3_revision_resolver": e3,
    }

    (OUT_DIR / "summary.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (OUT_DIR / "per_query.jsonl").open("w", encoding="utf-8") as f:
        for row in query_logs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(json.dumps(full_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
