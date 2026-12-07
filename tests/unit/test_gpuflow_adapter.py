"""Unit tests for M4 GPUFlow v0.3.0 orchestrator integration."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

try:
    from docflow.integrations.gpuflow_adapter import (
        GPUFlowIngestionOrchestrator,
        IngestionItem,
    )
    from gpuflow import CpuOnlyProbe, ResourceManager, StatefulFakeProbe
except (ImportError, RuntimeError):
    pytest.skip("gpuflow>=0.3.0 is not installed in this environment", allow_module_level=True)
from fixtures.generate_m2_corpus import M2_DOCS_DIR, generate_m2_corpus


def _make_items(limit: int = 3) -> list[IngestionItem]:
    generate_m2_corpus()
    items: list[IngestionItem] = []
    for p in sorted(M2_DOCS_DIR.glob("*.pdf")):
        items.append(
            IngestionItem(
                doc_id=p.stem,
                pdf_path=p,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            )
        )
        if len(items) >= limit:
            break
    return items


def test_gpuflow_checkpoint_resume_and_invalidation(tmp_path: Path) -> None:
    items = _make_items(limit=2)
    rm = ResourceManager(probe=CpuOnlyProbe(total_ram_mb=16384, free_ram_mb=12000))
    orch = GPUFlowIngestionOrchestrator(
        tmp_path / "work",
        use_docling=False,
        use_neural=False,
        device="cpu",
        resource_manager=rm,
        enable_checkpoints=True,
    )

    rep1, sum1 = orch.run_batch(items, policy_name="resource_aware", job_id="run-1")
    assert rep1.status == "completed"
    assert sum1.completed_tasks == 6
    assert sum1.cache_hits == 0

    # Second run with identical inputs must hit checkpoint cache for all 6 tasks
    rep2, sum2 = orch.run_batch(items, policy_name="resource_aware", job_id="run-2")
    assert rep2.status == "completed"
    assert sum2.cache_hits == 6

    # Changing input fingerprint invalidates downstream tasks for that document
    modified_items = [
        IngestionItem(
            doc_id=items[0].doc_id,
            pdf_path=items[0].pdf_path,
            sha256="changed-fingerprint-sha256",
        ),
        items[1],
    ]
    rep3, sum3 = orch.run_batch(modified_items, policy_name="resource_aware", job_id="run-3")
    assert rep3.status == "completed"
    assert sum3.cache_hits == 3  # Only unmodified doc's 3 stages hit cache


def test_gpuflow_tight_vram_reduces_switches_with_batching_and_resource_aware(tmp_path: Path) -> None:
    items = _make_items(limit=3)

    def _run(policy_name: str):
        # 1200 MB free VRAM: Docling (650+350=1000) and Embed (520+220=740) cannot co-reside
        probe = StatefulFakeProbe(total_vram_mb=1200, external_vram_mb=0, total_ram_mb=16384)
        rm = ResourceManager(probe=probe, vram_safety_margin_mb=50)
        orch = GPUFlowIngestionOrchestrator(
            tmp_path / f"work_{policy_name}",
            use_docling=False,
            use_neural=False,
            device="cuda",
            resource_manager=rm,
            enable_checkpoints=False,
        )
        return orch.run_batch(items, policy_name=policy_name, job_id=f"tight-{policy_name}")

    rep_seq, sum_seq = _run("sequential")
    rep_sb, sum_sb = _run("stage_batching")
    rep_ra, sum_ra = _run("resource_aware")

    assert rep_seq.status == "completed"
    assert rep_sb.status == "completed"
    assert rep_ra.status == "completed"
    # Stage batching and resource_aware must incur fewer model switches than sequential
    assert sum_sb.model_switches < sum_seq.model_switches
    assert sum_ra.model_switches < sum_seq.model_switches
    assert sum_sb.model_loads <= sum_seq.model_loads
    assert sum_ra.model_loads <= sum_seq.model_loads


def test_gpuflow_permanent_vram_impossibility_fails_cleanly(tmp_path: Path) -> None:
    items = _make_items(limit=1)
    # 200 MB total VRAM cannot fit Docling (650+350 MB)
    probe = StatefulFakeProbe(total_vram_mb=200, external_vram_mb=0, total_ram_mb=16384)
    rm = ResourceManager(probe=probe, vram_safety_margin_mb=50)
    orch = GPUFlowIngestionOrchestrator(
        tmp_path / "work_oom",
        use_docling=False,
        use_neural=False,
        device="cuda",
        resource_manager=rm,
        enable_checkpoints=False,
    )
    rep, summary = orch.run_batch(items, policy_name="resource_aware", job_id="oom-test")
    assert rep.status != "completed"
    assert len(summary.failed_tasks) >= 1 or len(rep.blocked_tasks) >= 1


def test_gpuflow_cooperative_cancellation(tmp_path: Path) -> None:
    items = _make_items(limit=2)
    rm = ResourceManager(probe=CpuOnlyProbe(total_ram_mb=16384, free_ram_mb=12000))
    orch = GPUFlowIngestionOrchestrator(
        tmp_path / "work_cancel",
        use_docling=False,
        use_neural=False,
        device="cpu",
        resource_manager=rm,
        enable_checkpoints=False,
    )
    calls = {"n": 0}

    def _cancel_after_first() -> bool:
        calls["n"] += 1
        return calls["n"] > 2

    rep, summary = orch.run_batch(
        items,
        policy_name="sequential",
        job_id="cancel-test",
        cancel_check=_cancel_after_first,
    )
    assert rep.status == "cancelled"
    assert len(summary.cancelled_tasks) >= 1
