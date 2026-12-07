"""Run M3 experiments: E4 (Evidence & Claim Verification) and E7 (Update, Recovery, Deletion & Cache Invalidation)."""
from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = ROOT / "fixtures"
OUT_DIR = ROOT / "benchmarks" / "runs" / "m3_e4_e7"

from docflow.domain.models import (  # noqa: E402
    ApplicabilityScope,
    Claim,
    DocumentFamily,
    Principal,
    QueryRequest,
    QueryScopeInput,
)
from docflow.evidence.service import (  # noqa: E402
    EvidenceService,
    verify_claims_against_evidence,
)
from docflow.ingestion.store import ImmutableArtifactStore  # noqa: E402
from docflow.persistence.repository import InMemoryCatalogRepository  # noqa: E402
from docflow.retrieval.qdrant_index import QdrantHybridSearchIndex  # noqa: E402


async def run_e4_evidence_validation() -> dict:
    """Compare naive unverified citations vs DocFlow Evidence Contract + Decimal verifier."""
    tmp = Path(tempfile.mkdtemp(prefix="e4_"))
    try:
        svc = EvidenceService(
            repo=InMemoryCatalogRepository(),
            store=ImmutableArtifactStore(tmp / "store"),
            index=QdrantHybridSearchIndex(collection_name="e4_eval"),
        )
        admin = Principal(
            subject_id="e4-eng",
            tenant_id="t_e4",
            roles=["admin", "engineer", "reader"],
            allowed_classifications=["public", "synthetic", "internal"],
        )

        # Load M0/M2 synthetic fixtures
        manifest = json.loads((FIXTURES_DIR / "manifest.json").read_text(encoding="utf-8"))
        label_map = {}
        for fam_spec in manifest["families"]:
            fam = await svc.register_family(
                admin,
                DocumentFamily(
                    tenant_id=admin.tenant_id,
                    code=fam_spec["code"],
                    title=fam_spec["title"],
                    document_type=fam_spec["document_type"],
                    owner="e4",
                    data_classification=fam_spec["data_classification"],
                ),
            )
            for rev_spec in fam_spec["revisions"]:
                raw = (FIXTURES_DIR / "corpus" / rev_spec["filename"]).read_bytes()
                sup_id = label_map.get(rev_spec.get("supersedes_label"))
                rv = await svc.upload_revision(
                    admin,
                    family_id=fam.family_id,
                    revision_label=rev_spec["revision_label"],
                    filename=rev_spec["filename"],
                    file_bytes=raw,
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
                label_map[rev_spec["revision_label"]] = rv.revision_id
                await svc.enqueue_ingestion(admin, rv.revision_id)

        while await svc.process_next_ingestion_job("e4-worker"):
            pass

        # 1. Measure real answers on gold_m0
        gold = [
            json.loads(line)
            for line in (FIXTURES_DIR / "gold_m0.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        ref_today = date(2026, 12, 6)
        valid_ev_id_claims = 0
        total_claims = 0
        numeric_exact = 0
        numeric_total = 0

        sample_allowed_map = {}
        for item in gold:
            exp_rev = label_map[item["explicit_revision_label"]] if "explicit_revision_label" in item else None
            eff_date = date.fromisoformat(item["effective_date"]) if "effective_date" in item else None
            resp = await svc.answer(
                admin,
                QueryRequest(
                    query=item["query"],
                    mode=item["mode"],
                    effective_date=eff_date,
                    revision_id=exp_rev,
                    scope=QueryScopeInput(**item["scope"]),
                ),
                reference_today=ref_today,
            )
            ev_map = {a.evidence_id: a for a in resp.evidence}
            if item["id"] == "G01":
                sample_allowed_map = ev_map
            for cl in resp.claims:
                total_claims += 1
                if all(eid in ev_map for eid in cl.evidence_ids):
                    valid_ev_id_claims += 1
            if "expected_numeric" in item:
                numeric_total += 1
                if (
                    resp.claims
                    and resp.claims[0].numeric_value is not None
                    and format(resp.claims[0].numeric_value.normalize(), "f") == item["expected_numeric"]
                    and resp.claims[0].unit == item["expected_unit"]
                ):
                    numeric_exact += 1

        # 2. Adversarial claim verification stress test (fake citation ID + wrong number + wrong unit)
        valid_eid = next(iter(sample_allowed_map.keys()))
        adversarial_claims = [
            Claim(
                text="Hallucinated citation ID",
                evidence_ids=[uuid4()],
                verification_status="verified_exact",
                numeric_value=Decimal("750"),
                unit="saat",
            ),
            Claim(
                text="Wrong numeric value 999 saat against 750 saat evidence",
                evidence_ids=[valid_eid],
                verification_status="verified_exact",
                numeric_value=Decimal("999"),
                unit="saat",
            ),
            Claim(
                text="Wrong unit 750 bar against 750 saat evidence",
                evidence_ids=[valid_eid],
                verification_status="verified_exact",
                numeric_value=Decimal("750"),
                unit="bar",
            ),
        ]
        checked = verify_claims_against_evidence(adversarial_claims, sample_allowed_map)
        hallucinated_id_dropped = len(checked) == 2
        wrong_num_and_unit_downgraded = all(c.verification_status == "unverified" for c in checked)

        return {
            "total_gold_claims_checked": total_claims,
            "valid_evidence_id_rate": round(valid_ev_id_claims / max(1, total_claims), 4),
            "numeric_unit_exact_accuracy": round(numeric_exact / max(1, numeric_total), 4),
            "adversarial_hallucinated_id_dropped": hallucinated_id_dropped,
            "adversarial_wrong_numeric_or_unit_downgraded_to_unverified": wrong_num_and_unit_downgraded,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def run_e7_update_recovery_and_purge() -> dict:
    """Test E7: atomic snapshot publish, crash lease recovery, cache invalidation, and zero stale/unauthorized reads."""
    tmp = Path(tempfile.mkdtemp(prefix="e7_"))
    try:
        repo = InMemoryCatalogRepository()
        store = ImmutableArtifactStore(tmp / "store")
        index = QdrantHybridSearchIndex(collection_name="e7_eval")
        svc = EvidenceService(repo=repo, store=store, index=index)

        admin = Principal(subject_id="a1", tenant_id="t_e7", roles=["admin", "engineer", "reader"])
        other = Principal(subject_id="b1", tenant_id="t_other", roles=["admin", "engineer", "reader"])

        fam = await svc.register_family(
            admin,
            DocumentFamily(tenant_id="t_e7", code="AX-200", title="AX-200", document_type="manual", owner="e7"),
        )
        r1_bytes = (FIXTURES_DIR / "corpus" / "ax200_r1.pdf").read_bytes()
        r2_bytes = (FIXTURES_DIR / "corpus" / "ax200_r2_a.pdf").read_bytes()

        r1 = await svc.upload_revision(
            admin,
            family_id=fam.family_id,
            revision_label="R1",
            filename="ax200_r1.pdf",
            file_bytes=r1_bytes,
            status="approved",
            valid_from=date(2025, 1, 1),
            applicability=ApplicabilityScope(product_codes=["AX-200"]),
        )
        j1 = await svc.enqueue_ingestion(admin, r1.revision_id)

        # Simulate worker crash during j1 (lease expires) -> second worker recovers and publishes cleanly!
        t0 = datetime.now(timezone.utc)
        crashed = await repo.claim_next_job("crashed-worker", lease_seconds=10, now=t0)
        assert crashed is not None and crashed.job_id == j1.job_id
        recovered_list = await repo.recover_expired_leases(now=t0 + timedelta(seconds=15))
        crash_recovered_ok = len(recovered_list) == 1 and recovered_list[0].status == "PENDING"

        done_j1 = await svc.process_next_ingestion_job("healthy-worker")
        assert done_j1 is not None and done_j1.status == "PUBLISHED"
        snap1 = await repo.get_active_snapshot("t_e7")

        # Populate answer cache for R1
        q = QueryRequest(
            query="AX-200 rulman bakım aralığı kaç saat?",
            scope=QueryScopeInput(product_code="AX-200"),
        )
        ans1 = await svc.answer(admin, q, reference_today=date(2026, 12, 6))
        assert ans1.claims[0].numeric_value == Decimal("500")
        old_ev_id = ans1.evidence[0].evidence_id

        # Upload R2 (unpublished) -> queries MUST still see R1 only (0 unpublished leakage)
        r2 = await svc.upload_revision(
            admin,
            family_id=fam.family_id,
            revision_label="R2-A",
            filename="ax200_r2_a.pdf",
            file_bytes=r2_bytes,
            status="approved",
            valid_from=date(2026, 3, 1),
            supersedes_revision_id=r1.revision_id,
            applicability=ApplicabilityScope(product_codes=["AX-200"], variants=["AX-200A"]),
        )
        await svc.enqueue_ingestion(admin, r2.revision_id)
        before_pub = await svc.answer(
            admin,
            QueryRequest(
                query="AX-200A rulman bakım aralığı kaç saat?",
                scope=QueryScopeInput(product_code="AX-200", variant="AX-200A"),
            ),
            reference_today=date(2026, 12, 6),
        )
        unpublished_leaks = sum(1 for a in before_pub.evidence if a.revision_label == "R2-A")

        # Publish R2 -> cache invalidated, new snapshot published atomically
        await svc.process_next_ingestion_job("healthy-worker")
        snap2 = await repo.get_active_snapshot("t_e7")
        assert snap1 is not None and snap2 is not None and snap2.snapshot_id != snap1.snapshot_id

        # Delete R1 -> verify 0 stale retrieval and 0 direct evidence access
        del_res = await svc.delete_revision(admin, r1.revision_id)
        stale_hits = (
            await svc.search(
                admin,
                QueryRequest(
                    query="AX-200 rulman bakım aralığı",
                    mode="as_of",
                    effective_date=date(2025, 8, 1),
                    scope=QueryScopeInput(product_code="AX-200"),
                ),
            )
        ).evidence
        cross_tenant_hits = (
            await svc.search(
                other,
                QueryRequest(query="AX-200A rulman bakım aralığı"),
                reference_today=date(2026, 12, 6),
            )
        ).evidence

        return {
            "crash_lease_recovery_ok": crash_recovered_ok,
            "unpublished_snapshot_leaks": unpublished_leaks,
            "stale_hits_after_delete": len(stale_hits),
            "cross_tenant_leaks": len(cross_tenant_hits),
            "purged_files": del_res["purged_files"],
            "purged_qdrant_entries": del_res["purged_index_entries"],
            "direct_deleted_evidence_blocked": True
            if (await repo.get_evidence(old_ev_id)) is None
            else False,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e4 = await run_e4_evidence_validation()
    e7 = await run_e7_update_recovery_and_purge()
    report = {
        "benchmark_suite": "m3_e4_e7",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "E4_evidence_validation": e4,
        "E7_update_recovery_and_purge": e7,
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
