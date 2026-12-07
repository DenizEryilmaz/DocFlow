"""M4 Experiment E5: Real GPUFlow v0.3.0 scheduling benchmark on RTX 5060.

Compares SequentialPolicy vs StageBatchingPolicy vs ResourceAwarePolicy on a real
multi-document Docling + intfloat/multilingual-e5-small workload, recording:
- real wall-clock makespan (cold & warm)
- model loads, model switches, model unloads
- observed peak PyTorch CUDA VRAM and GPUFlow telemetry JSONL
- tight-VRAM eviction scenario (forcing real unload/reload when models cannot co-reside)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from docflow.integrations.gpuflow_adapter import (
    GPUFlowIngestionOrchestrator,
    IngestionItem,
)
from gpuflow import NvidiaSmiProbe, ResourceManager, StatefulFakeProbe
import torch
from fixtures.generate_m2_corpus import M2_DOCS_DIR, generate_m2_corpus


def _peak_cuda_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)


def _reset_cuda_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def run_e5() -> dict:
    out_dir = ROOT / "benchmarks" / "runs" / "m4_e5_gpuflow"
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        generate_m2_corpus()
        all_items: list[IngestionItem] = [
            IngestionItem(
                doc_id=p.stem,
                pdf_path=p,
                sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                always_docling=True,
            )
            for p in sorted(M2_DOCS_DIR.glob("*.pdf"))
        ]
        # Pick 4 documents spanning digital, table-heavy, and scanned OCR
        selected = [all_items[0], all_items[1], all_items[-2], all_items[-1]]

        policies = ["sequential", "stage_batching", "resource_aware"]
        cuda_available = torch.cuda.is_available()
        device = "cuda" if cuda_available else "cpu"

        # Scenario A: Real host probe (8 GB RTX 5060 — both models can co-reside)
        real_host_results = {}
        for pol in policies:
            _reset_cuda_peak()
            probe = NvidiaSmiProbe() if cuda_available else None
            rm = ResourceManager(probe=probe) if probe else ResourceManager()
            orch = GPUFlowIngestionOrchestrator(
                td_path / f"host_{pol}",
                use_docling=True,
                use_neural=True,
                device=device,
                resource_manager=rm,
                enable_checkpoints=False,
            )
            tel_path = out_dir / f"telemetry_host_{pol}.jsonl"
            rep, summary = orch.run_batch(
                selected,
                policy_name=pol,
                job_id=f"e5-host-{pol}",
                telemetry_path=tel_path,
            )
            real_host_results[pol] = {
                "run_type": "real",
                "status": summary.status,
                "wall_sec": summary.wall_sec,
                "model_loads": summary.model_loads,
                "model_switches": summary.model_switches,
                "model_unloads": summary.model_unloads,
                "completed_tasks": summary.completed_tasks,
                "pytorch_peak_vram_mb": _peak_cuda_mb(),
            }

        # Scenario B: Tight-VRAM budget (1200 MB cap) forcing real unload/reload on real Docling + E5
        tight_vram_results = {}
        for pol in policies:
            _reset_cuda_peak()
            probe = StatefulFakeProbe(total_vram_mb=1200, external_vram_mb=0, total_ram_mb=16384)
            rm = ResourceManager(probe=probe, vram_safety_margin_mb=50)
            orch = GPUFlowIngestionOrchestrator(
                td_path / f"tight_{pol}",
                use_docling=True,
                use_neural=True,
                device=device,
                resource_manager=rm,
                enable_checkpoints=False,
            )
            tel_path = out_dir / f"telemetry_tight_{pol}.jsonl"
            rep, summary = orch.run_batch(
                selected,
                policy_name=pol,
                job_id=f"e5-tight-{pol}",
                telemetry_path=tel_path,
            )
            tight_vram_results[pol] = {
                "run_type": "real_models_simulated_1200mb_vram_cap",
                "status": summary.status,
                "wall_sec": summary.wall_sec,
                "model_loads": summary.model_loads,
                "model_switches": summary.model_switches,
                "model_unloads": summary.model_unloads,
                "completed_tasks": summary.completed_tasks,
                "pytorch_peak_vram_mb": _peak_cuda_mb(),
            }

    seq_tight = tight_vram_results["sequential"]
    ra_tight = tight_vram_results["resource_aware"]
    switch_reduction_pct = (
        round((seq_tight["model_switches"] - ra_tight["model_switches"]) / seq_tight["model_switches"] * 100.0, 2)
        if seq_tight["model_switches"] > 0
        else 0.0
    )
    makespan_delta_pct = (
        round((seq_tight["wall_sec"] - ra_tight["wall_sec"]) / seq_tight["wall_sec"] * 100.0, 2)
        if seq_tight["wall_sec"] > 0
        else 0.0
    )

    summary_doc = {
        "experiment": "E5_gpuflow_scheduling",
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if cuda_available else "cpu",
        "doc_count": len(selected),
        "real_host_8gb_vram": real_host_results,
        "tight_1200mb_vram_cap": tight_vram_results,
        "tight_vram_comparison": {
            "sequential_switches": seq_tight["model_switches"],
            "resource_aware_switches": ra_tight["model_switches"],
            "switch_reduction_pct": switch_reduction_pct,
            "makespan_reduction_pct": makespan_delta_pct,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")
    return summary_doc


if __name__ == "__main__":
    res = run_e5()
    print(json.dumps(res, indent=2))
