"""Compare GPUFlow policies using Docling OCR and multilingual E5 embeddings."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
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

from docflow.integrations.gpuflow_adapter import GPUFlowIngestionOrchestrator, IngestionItem
from fixtures.generate_m2_corpus import M2_DOCS_DIR, generate_m2_corpus
from gpuflow import NvidiaSmiProbe, ResourceManager, StatefulFakeProbe
import torch


POLICIES = ("sequential", "stage_batching", "resource_aware")


def _run_policy(
    items: list[IngestionItem],
    *,
    policy: str,
    scenario: str,
    device: str,
    manager: ResourceManager,
    work_dir: Path,
    out_dir: Path,
) -> dict:
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    orchestrator = GPUFlowIngestionOrchestrator(
        work_dir / f"{scenario}_{policy}",
        use_docling=True,
        use_neural=True,
        device=device,
        resource_manager=manager,
        enable_checkpoints=False,
    )
    telemetry_path = out_dir / f"telemetry_{scenario}_{policy}.jsonl"
    before = manager.snapshot()
    report, summary = orchestrator.run_batch(
        items,
        policy_name=policy,
        job_id=f"e5-{scenario}-{policy}",
        telemetry_path=telemetry_path,
    )
    embedded_documents = []
    for result in report.results.values():
        packaged = result.artifacts.get("packaged")
        if packaged is not None:
            artifact = json.loads(Path(packaged.path).read_text(encoding="utf-8"))
            embedded_documents.append({
                "doc_id": artifact["doc_id"],
                "embedding_count": artifact["embedding_count"],
                "embedding_device": artifact["embedding_device"],
            })

    return {
        "status": summary.status,
        "wall_sec": summary.wall_sec,
        "gpuflow_version": summary.gpuflow_version,
        "model_loads": summary.model_loads,
        "model_switches": summary.model_switches,
        "model_unloads": summary.model_unloads,
        "completed_tasks": summary.completed_tasks,
        "embedded_documents": embedded_documents,
        "failed_tasks": report.failure_details,
        "blocked_tasks": report.blocked_tasks,
        "cleanup_errors": report.cleanup_errors,
        "telemetry_errors": report.telemetry_errors,
        "pytorch_peak_allocated_mib": (
            round(torch.cuda.max_memory_allocated() / 2**20, 2) if device == "cuda" else None
        ),
        "resources_before": asdict(before),
        "resources_after": asdict(manager.snapshot()),
        "ram_safety_margin_mib": manager.ram_safety_margin_mb,
        "vram_safety_margin_mib": manager.vram_safety_margin_mb,
        "telemetry": telemetry_path.name,
    }


def run_e5(
    *,
    out_dir: Path | None = None,
    mode: str = "all",
    policies: tuple[str, ...] = POLICIES,
    host_ram_safety_margin_mib: int = 1024,
    document_count: int = 4,
) -> dict:
    started = datetime.now(timezone.utc)
    if out_dir is None:
        out_dir = ROOT / "benchmarks" / "runs" / "m4_e5_gpuflow" / started.strftime("%Y%m%dT%H%M%S%fZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists() or any(out_dir.glob("telemetry_*.jsonl")):
        raise ValueError(f"Benchmark output already exists in {out_dir}. Choose a fresh output directory.")

    generate_m2_corpus()
    pdfs = sorted(M2_DOCS_DIR.glob("*.pdf"))
    if not 1 <= document_count <= len(pdfs):
        raise ValueError(f"document_count must be between 1 and {len(pdfs)}")
    if document_count == 4:
        selected_paths = pdfs[:2] + pdfs[-2:]
    elif document_count == 1:
        selected_paths = pdfs[:1]
    else:
        selected_paths = [pdfs[index * (len(pdfs) - 1) // (document_count - 1)] for index in range(document_count)]
    selected = [
        IngestionItem(
            doc_id=pdf.stem,
            pdf_path=pdf,
            sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),
            always_docling=True,
        )
        for pdf in selected_paths
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if mode in {"host", "all"} and device != "cuda":
        raise RuntimeError("The live GPU scenario requires PyTorch with CUDA.")

    summary = {
        "experiment": "E5_gpuflow_scheduling",
        "started_at": started.isoformat(),
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "pytorch_version": torch.__version__,
        "documents": [item.doc_id for item in selected],
        "scenarios": {},
    }
    scenarios = ("host", "simulated") if mode == "all" else (mode,)
    with tempfile.TemporaryDirectory() as tmp_dir:
        for scenario in scenarios:
            results = {}
            for policy in policies:
                if scenario == "host":
                    manager = ResourceManager(
                        probe=NvidiaSmiProbe(),
                        ram_safety_margin_mb=host_ram_safety_margin_mib,
                    )
                else:
                    manager = ResourceManager(
                        probe=StatefulFakeProbe(total_vram_mb=1200, external_vram_mb=0, total_ram_mb=16384),
                        vram_safety_margin_mb=50,
                    )
                print(f"Running {scenario}: {policy}", file=sys.stderr, flush=True)
                results[policy] = _run_policy(
                    selected,
                    policy=policy,
                    scenario=scenario,
                    device=device,
                    manager=manager,
                    work_dir=Path(tmp_dir),
                    out_dir=out_dir,
                )
            summary["scenarios"][scenario] = {
                "admission": "measured_host_resources" if scenario == "host" else "simulated_1200_mib_vram_budget",
                "policies": results,
            }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--scenario", choices=("host", "simulated", "all"), default="all")
    parser.add_argument("--policy", choices=POLICIES, action="append", help="Repeat to run multiple policies.")
    parser.add_argument("--host-ram-safety-margin-mib", type=int, default=1024)
    parser.add_argument("--documents", type=int, default=4, help="Number of PDFs sampled across the M2 corpus.")
    args = parser.parse_args()
    if args.host_ram_safety_margin_mib < 0:
        parser.error("--host-ram-safety-margin-mib must be non-negative")
    result = run_e5(
        out_dir=args.output_dir,
        mode=args.scenario,
        policies=tuple(dict.fromkeys(args.policy)) if args.policy else POLICIES,
        host_ram_safety_margin_mib=args.host_ram_safety_margin_mib,
        document_count=args.documents,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if any(
        policy["status"] != "completed"
        for scenario in result["scenarios"].values()
        for policy in scenario["policies"].values()
    ):
        sys.exit(1)
