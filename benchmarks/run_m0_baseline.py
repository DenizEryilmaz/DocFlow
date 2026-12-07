"""Run M0 CPU-only baseline evaluation across BM25, Dense, and Hybrid modes + Unfiltered RAG comparison."""
from __future__ import annotations

import asyncio
import json
import platform
import shutil
import sys
import tempfile
import time
from datetime import date, datetime, timezone
from pathlib import Path
from uuid import UUID

import psutil

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "fixtures"
RUNS_DIR = ROOT / "benchmarks" / "runs" / "m0_baseline"

from docflow.domain.models import (  # noqa: E402
    ApplicabilityScope,
    DocumentFamily,
    Principal,
    QueryRequest,
    QueryScopeInput,
)
from docflow.evidence.service import CompareRequest, EvidenceService  # noqa: E402
from docflow.ingestion.store import ImmutableArtifactStore  # noqa: E402
from docflow.persistence.repository import InMemoryCatalogRepository  # noqa: E402
from docflow.retrieval.hybrid import RetrievalMode  # noqa: E402


async def ingest_mini_corpus(
    service: EvidenceService,
    principal: Principal,
) -> tuple[dict[str, UUID], float, int]:
    manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
    label_to_rev_id: dict[str, UUID] = {}
    t0 = time.perf_counter()

    for fam_spec in manifest["families"]:
        fam = await service.register_family(
            principal,
            DocumentFamily(
                tenant_id=principal.tenant_id,
                code=fam_spec["code"],
                title=fam_spec["title"],
                document_type=fam_spec["document_type"],
                owner="benchmark",
                data_classification=fam_spec["data_classification"],
            ),
        )
        for rev_spec in fam_spec["revisions"]:
            pdf_bytes = (FIXTURES_DIR / "corpus" / rev_spec["filename"]).read_bytes()
            sup_label = rev_spec.get("supersedes_label")
            sup_id = label_to_rev_id[sup_label] if sup_label else None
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
            label_to_rev_id[rev_spec["revision_label"]] = rev.revision_id
            await service.enqueue_ingestion(principal, rev.revision_id)

    jobs_done = 0
    while True:
        j = await service.process_next_ingestion_job(worker_id="m0-bench-worker")
        if j is None:
            break
        assert j.status == "PUBLISHED", f"Job failed: {j}"
        jobs_done += 1

    elapsed_sec = time.perf_counter() - t0
    return label_to_rev_id, elapsed_sec, jobs_done


async def evaluate_mode(
    service: EvidenceService,
    principal: Principal,
    gold_items: list[dict],
    label_to_rev_id: dict[str, UUID],
    retrieval_mode: RetrievalMode,
    reference_today: date,
) -> tuple[dict, list[dict]]:
    records: list[dict] = []
    status_correct = 0
    revision_exact = 0
    numeric_exact = 0
    numeric_total = 0
    wrong_operational_revision = 0
    valid_citation_claims = 0
    total_claims = 0
    latencies_ms: list[float] = []

    for item in gold_items:
        service.invalidate_cache()
        explicit_rev = (
            label_to_rev_id[item["explicit_revision_label"]]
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
        resp = await service.answer(
            principal,
            req,
            retrieval_mode=retrieval_mode,
            reference_today=reference_today,
        )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(lat_ms)

        got_revs = sorted({anc.revision_label for anc in resp.evidence})
        exp_revs = sorted(item["expected_revisions"])

        st_ok = resp.status == item["expected_status"]
        if "expected_operational_valid" in item:
            st_ok = st_ok and (resp.operational_valid == item["expected_operational_valid"])
        if "expected_missing_context" in item:
            st_ok = st_ok and (resp.missing_context_fields == item["expected_missing_context"])
        if st_ok:
            status_correct += 1

        rev_ok = (got_revs == exp_revs) if exp_revs else (len(got_revs) == 0)
        if rev_ok:
            revision_exact += 1

        # Track wrong-revision selection in operational queries
        if item["mode"] in ("current", "as_of") and got_revs and got_revs != exp_revs:
            wrong_operational_revision += 1

        # Verify claim citation integrity
        ev_id_set = {anc.evidence_id for anc in resp.evidence}
        for cl in resp.claims:
            total_claims += 1
            if cl.evidence_ids and all(eid in ev_id_set for eid in cl.evidence_ids):
                valid_citation_claims += 1

        num_ok = None
        if "expected_numeric" in item:
            numeric_total += 1
            if resp.claims and resp.claims[0].numeric_value is not None:
                got_num = format(resp.claims[0].numeric_value.normalize(), "f")
                num_ok = (got_num == item["expected_numeric"]) and (
                    resp.claims[0].unit == item["expected_unit"]
                )
            else:
                num_ok = False
            if num_ok:
                numeric_exact += 1

        records.append(
            {
                "id": item["id"],
                "retrieval_mode": retrieval_mode,
                "expected_status": item["expected_status"],
                "actual_status": resp.status,
                "status_ok": st_ok,
                "expected_revisions": exp_revs,
                "actual_revisions": got_revs,
                "revision_ok": rev_ok,
                "numeric_ok": num_ok,
                "latency_ms": round(lat_ms, 3),
                "warnings": resp.warnings,
            }
        )

    summary = {
        "retrieval_mode": retrieval_mode,
        "total_questions": len(gold_items),
        "status_accuracy": round(status_correct / len(gold_items), 4),
        "revision_exact_match": round(revision_exact / len(gold_items), 4),
        "numeric_unit_exact_accuracy": round(numeric_exact / max(1, numeric_total), 4),
        "wrong_operational_revision_count": wrong_operational_revision,
        "claim_valid_evidence_id_rate": round(valid_citation_claims / max(1, total_claims), 4),
        "p50_latency_ms": round(sorted(latencies_ms)[len(latencies_ms) // 2], 3),
        "max_latency_ms": round(max(latencies_ms), 3),
    }
    return summary, records


async def evaluate_unfiltered_rag_baseline(
    service: EvidenceService,
    principal: Principal,
    gold_items: list[dict],
) -> dict:
    """Measure naive unfiltered RAG (no Revision & Applicability Resolver) on the exact same index."""
    snap = await service.repo.get_active_snapshot(principal.tenant_id)
    assert snap is not None
    all_runs = {UUID(v) for v in snap.revision_run_map.values()}
    revisions = {r.revision_id: r for r in await service.repo.list_revisions(principal.tenant_id)}

    wrong_revision_hits = 0
    operational_items = [g for g in gold_items if g["mode"] in ("current", "as_of")]
    for item in operational_items:
        cands = service.index.search(
            tenant_id=principal.tenant_id,
            eligible_run_ids=all_runs,
            query=item["query"],
            top_k=1,
            mode="hybrid",
        )
        top_rev = revisions[cands[0].element.revision_id].revision_label if cands else None
        exp = item["expected_revisions"]
        if (exp and top_rev not in exp) or (not exp and top_rev is not None):
            wrong_revision_hits += 1

    return {
        "baseline": "unfiltered_naive_rag",
        "operational_questions": len(operational_items),
        "wrong_or_unsafe_revision_count": wrong_revision_hits,
        "wrong_revision_rate": round(wrong_revision_hits / max(1, len(operational_items)), 4),
    }


async def main() -> None:
    if not (FIXTURES_DIR / "manifest.json").exists():
        from fixtures.generate_mini_corpus import generate_corpus

        generate_corpus()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="docflow_m0_"))
    proc = psutil.Process()
    rss_before_mb = proc.memory_info().rss / (1024 * 1024)

    try:
        repo = InMemoryCatalogRepository()
        store = ImmutableArtifactStore(tmp_dir / "artifacts")
        service = EvidenceService(repo=repo, store=store)
        principal = Principal(
            subject_id="bench-engineer",
            tenant_id="tenant_bench",
            roles=["admin", "engineer", "reader"],
            allowed_classifications=["public", "synthetic", "internal"],
        )

        label_map, ingest_sec, jobs_done = await ingest_mini_corpus(service, principal)
        rss_after_ingest_mb = proc.memory_info().rss / (1024 * 1024)

        gold_items = [
            json.loads(line)
            for line in (FIXTURES_DIR / "gold_m0.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ref_today = date.fromisoformat("2026-12-06")

        mode_summaries = []
        all_records = []
        for mode in ("bm25", "dense", "hybrid"):
            summary, recs = await evaluate_mode(
                service, principal, gold_items, label_map, mode, ref_today
            )
            mode_summaries.append(summary)
            all_records.extend(recs)

        unfiltered = await evaluate_unfiltered_rag_baseline(service, principal, gold_items)

        # Verify compare diff between AX-200 R1 and R2-A
        diff_resp = await service.compare(
            principal,
            CompareRequest(
                base_revision_id=label_map["R1"],
                target_revision_id=label_map["R2-A"],
            ),
        )

        report = {
            "benchmark_id": "m0_cpu_baseline",
            "execution_type": "real_cpu_execution_with_non_neural_hash_dense_baseline",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "environment": {
                "os": platform.platform(),
                "python": sys.version.split()[0],
                "cpu_logical_cores": psutil.cpu_count(logical=True),
                "process_rss_before_mb": round(rss_before_mb, 2),
                "process_rss_after_ingest_mb": round(rss_after_ingest_mb, 2),
                "dense_embedder_id": service.index.embedder.model_id,
                "parser_name": "pymupdf-baseline (OCR disabled in M0 CPU baseline)",
            },
            "ingestion": {
                "revisions_ingested": jobs_done,
                "makespan_sec": round(ingest_sec, 4),
                "pages_per_sec": round(jobs_done / max(0.001, ingest_sec), 2),
            },
            "docflow_resolver_results": mode_summaries,
            "naive_unfiltered_rag_comparison": unfiltered,
            "sample_compare_r1_vs_r2a_changes": len(diff_resp.changes),
        }

        (RUNS_DIR / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with (RUNS_DIR / "per_query.jsonl").open("w", encoding="utf-8") as f:
            for r in all_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
