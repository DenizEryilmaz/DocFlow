"""Real GPUFlow v0.3.0 adapter for DocFlow multi-stage ingestion pipelines.

Integrates DocFlow's preflight (CPU), Docling layout+OCR (GPU/CPU), and neural embedding
(GPU/CPU) stages with GPUFlow's TaskGraph, ResourceManager, StageCheckpointStore,
TelemetryRecorder, and Sequential/StageBatching/ResourceAware scheduler policies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable
from uuid import uuid4


def _ensure_gpuflow_importable() -> None:
    try:
        import gpuflow  # noqa: F401
        return
    except ImportError:
        pass
    candidate = Path(__file__).resolve().parents[4] / "gpuflow" / "src"
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))
    try:
        import gpuflow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "gpuflow>=0.3.0 is required for DocFlow GPUFlow orchestration. "
            "Install gpuflow or place the gpuflow repository alongside docflow."
        ) from exc


_ensure_gpuflow_importable()

import gpuflow
from gpuflow import (
    ArtifactRef,
    AutoSystemProbe,
    EngineAdapter,
    ExecutionContext,
    ExecutionReport,
    ExecutionRunner,
    ResourceAwarePolicy,
    ResourceManager,
    ResourceSpec,
    SchedulerPolicy,
    SequentialPolicy,
    StageBatchingPolicy,
    StageCheckpointStore,
    TaskCancelledError,
    TaskGraph,
    TaskResult,
    TaskSpec,
    TelemetryRecorder,
    file_sha256,
)

from docflow.parsing.docling_adapter import DoclingLayoutOCRAdapter
from docflow.parsing.pdf_backend import BaselineDocumentParser


def _release_cuda_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def _write_json_artifact(path: Path, payload: dict[str, Any]) -> ArtifactRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return ArtifactRef(path=str(path), sha256=file_sha256(path), media_type="application/json")


class DocFlowPreflightAdapter:
    """CPU-only PDF preflight adapter (zero GPU reservation)."""

    name = "docflow_preflight"

    def __init__(self, artifact_dir: Path) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.parser = BaselineDocumentParser()
        self.loaded_models: set[str] = set()
        self.cancelled_ids: list[str] = []

    def health(self) -> bool:
        return True

    def capabilities(self) -> set[str]:
        return {"load", "unload", "execute", "cancel"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        self.loaded_models.add(model)
        return 0.0

    def unload(self, model: str) -> float:
        self.loaded_models.discard(model)
        return 0.0

    def cancel(self, task_id: str) -> None:
        self.cancelled_ids.append(task_id)

    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult:
        if context and context.cancel_check():
            raise TaskCancelledError(f"Task '{task.id}' cancelled before preflight.")
        payload = task.payload_copy()
        pdf_path = Path(payload["pdf_path"])
        data = pdf_path.read_bytes()
        profiles = self.parser.preflight_pdf(data)
        needs_ocr = bool(payload.get("force_ocr", False)) or any(
            p.needs_ocr or p.recommended_tier == "layout_ocr" for p in profiles
        )
        out_payload = {
            "doc_id": payload["doc_id"],
            "filename": pdf_path.name,
            "page_count": len(profiles),
            "needs_ocr": needs_ocr,
            "profiles": [
                {
                    "page_number": p.page_number,
                    "char_count": p.char_count,
                    "needs_ocr": p.needs_ocr,
                    "recommended_tier": p.recommended_tier,
                }
                for p in profiles
            ],
        }
        artifact = _write_json_artifact(self.artifact_dir / f"{task.id.replace('::', '_')}.json", out_payload)
        return TaskResult(
            task_id=task.id,
            metadata={
                "doc_id": payload["doc_id"],
                "page_count": len(profiles),
                "needs_ocr": needs_ocr,
            },
            artifacts={"preflight": artifact},
            producer_model=f"{self.name}:{task.model}",
        )


class DocFlowDoclingAdapter:
    """Docling layout+OCR adapter with real load/unload VRAM lifecycle."""

    name = "docflow_docling"

    def __init__(
        self,
        artifact_dir: Path,
        *,
        use_docling: bool = True,
        do_ocr: bool = True,
        stateful_probe: Any | None = None,
        model_vram_mb: int = 650,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.use_docling = use_docling
        self.do_ocr = do_ocr
        self.stateful_probe = stateful_probe
        self.model_vram_mb = model_vram_mb
        self._adapter: DoclingLayoutOCRAdapter | None = None
        self._baseline = BaselineDocumentParser()
        self.loaded_models: set[str] = set()
        self.load_count = 0
        self.unload_count = 0
        self.cancelled_ids: list[str] = []

    def health(self) -> bool:
        return True

    def capabilities(self) -> set[str]:
        return {"load", "unload", "execute", "cancel"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        if model in self.loaded_models:
            return 0.0
        t0 = time.perf_counter()
        if self.use_docling:
            self._adapter = DoclingLayoutOCRAdapter(do_ocr=self.do_ocr)
            self._adapter._get_converter()
        self.loaded_models.add(model)
        self.load_count += 1
        if self.stateful_probe is not None:
            self.stateful_probe.allocate_model((self.name, model), self.model_vram_mb)
        return round(time.perf_counter() - t0, 4)

    def unload(self, model: str) -> float:
        if model not in self.loaded_models:
            return 0.0
        t0 = time.perf_counter()
        self._adapter = None
        self.loaded_models.discard(model)
        self.unload_count += 1
        if self.stateful_probe is not None:
            self.stateful_probe.free_model((self.name, model))
        _release_cuda_memory()
        return round(time.perf_counter() - t0, 4)

    def cancel(self, task_id: str) -> None:
        self.cancelled_ids.append(task_id)

    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult:
        if context and context.cancel_check():
            raise TaskCancelledError(f"Task '{task.id}' cancelled before Docling parse.")
        payload = task.payload_copy()
        pdf_path = Path(payload["pdf_path"])
        data = pdf_path.read_bytes()

        preflight_res = next(iter(context.parent_results.values()), None) if context else None
        needs_ocr = True
        if preflight_res is not None and not payload.get("always_docling", False):
            needs_ocr = bool(preflight_res.metadata.get("needs_ocr", True))

        fam_id, rev_id, run_id = uuid4(), uuid4(), uuid4()
        if self.use_docling and needs_ocr:
            if self._adapter is None:
                self.load(task.model)
            assert self._adapter is not None
            elements = self._adapter.parse_document(
                data=data,
                mime_type="application/pdf",
                tenant_id="default",
                family_id=fam_id,
                revision_id=rev_id,
                ingestion_run_id=run_id,
            )
            backend = "docling-layout-ocr"
        else:
            elements, _profiles = self._baseline.parse_document(
                data=data,
                mime_type="application/pdf",
                tenant_id="default",
                family_id=fam_id,
                revision_id=rev_id,
                ingestion_run_id=run_id,
            )
            backend = "pymupdf-baseline"

        out_payload = {
            "doc_id": payload["doc_id"],
            "filename": pdf_path.name,
            "parser_backend": backend,
            "element_count": len(elements),
            "texts": [el.normalized_text for el in elements if el.normalized_text.strip()],
        }
        artifact = _write_json_artifact(self.artifact_dir / f"{task.id.replace('::', '_')}.json", out_payload)
        return TaskResult(
            task_id=task.id,
            metadata={
                "doc_id": payload["doc_id"],
                "element_count": len(elements),
                "parser_backend": backend,
            },
            artifacts={"parsed": artifact},
            producer_model=f"{self.name}:{task.model}",
        )


class DocFlowEmbedAdapter:
    """Package parsed text and optionally run a local embedding model for batch experiments."""

    name = "docflow_embed"

    def __init__(
        self,
        artifact_dir: Path,
        *,
        use_neural: bool = False,
        device: str | None = None,
        stateful_probe: Any | None = None,
        model_vram_mb: int = 520,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.use_neural = use_neural
        self.device = device
        self.stateful_probe = stateful_probe
        self.model_vram_mb = model_vram_mb
        self._encoder: Any = None
        self.loaded_models: set[str] = set()
        self.load_count = 0
        self.unload_count = 0
        self.cancelled_ids: list[str] = []

    def health(self) -> bool:
        return True

    def capabilities(self) -> set[str]:
        return {"load", "unload", "execute", "cancel"}

    def estimate_resources(self, task: TaskSpec) -> ResourceSpec:
        return task.resources

    def load(self, model: str) -> float:
        if model in self.loaded_models:
            return 0.0
        t0 = time.perf_counter()
        if self.use_neural:
            from sentence_transformers import SentenceTransformer

            self._encoder = SentenceTransformer(model, device=self.device)
        self.loaded_models.add(model)
        self.load_count += 1
        if self.stateful_probe is not None:
            self.stateful_probe.allocate_model((self.name, model), self.model_vram_mb)
        return round(time.perf_counter() - t0, 4)

    def unload(self, model: str) -> float:
        if model not in self.loaded_models:
            return 0.0
        t0 = time.perf_counter()
        self._encoder = None
        self.loaded_models.discard(model)
        self.unload_count += 1
        if self.stateful_probe is not None:
            self.stateful_probe.free_model((self.name, model))
        _release_cuda_memory()
        return round(time.perf_counter() - t0, 4)

    def cancel(self, task_id: str) -> None:
        self.cancelled_ids.append(task_id)

    def execute(self, task: TaskSpec, context: ExecutionContext | None = None) -> TaskResult:
        if context and context.cancel_check():
            raise TaskCancelledError(f"Task '{task.id}' cancelled before packaging.")
        if context is None or not context.parent_results:
            raise RuntimeError(f"Task '{task.id}' requires parsed parent artifact.")

        parent_res = next(iter(context.parent_results.values()))
        parsed_path = Path(parent_res.artifacts["parsed"].path)
        raw = json.loads(parsed_path.read_text(encoding="utf-8"))
        texts: list[str] = list(raw.get("texts") or [])

        if task.model not in self.loaded_models:
            self.load(task.model)

        out_payload: dict[str, Any] = {
            "doc_id": raw["doc_id"],
            "chunk_count": len(texts),
            "stage_model": task.model,
        }
        if self._encoder is not None:
            passages = [f"passage: {text}" for text in texts] if "e5" in task.model.lower() else texts
            vectors = self._encoder.encode(passages, normalize_embeddings=True, show_progress_bar=False)
            out_payload.update(
                embedding_count=len(vectors),
                embedding_device=str(self._encoder.device),
            )
        artifact = _write_json_artifact(self.artifact_dir / f"{task.id.replace('::', '_')}.json", out_payload)
        return TaskResult(
            task_id=task.id,
            metadata=out_payload,
            artifacts={"packaged": artifact},
            producer_model=f"{self.name}:{task.model}",
        )


@dataclass(frozen=True)
class IngestionItem:
    doc_id: str
    pdf_path: Path
    sha256: str
    force_ocr: bool = False
    always_docling: bool = False


@dataclass
class GPUFlowBatchSummary:
    policy: str
    status: str
    gpuflow_version: str
    wall_sec: float
    model_loads: int
    model_switches: int
    model_unloads: int
    cache_hits: int
    completed_tasks: int
    failed_tasks: dict[str, str] = field(default_factory=dict)
    cancelled_tasks: list[str] = field(default_factory=list)
    execution_order: list[str] = field(default_factory=list)
    telemetry_path: str | None = None


class GPUFlowIngestionOrchestrator:
    """Builds and runs a multi-document DocFlow ingestion DAG via GPUFlow v0.3.0."""

    STAGE_RANK = {"preflight": 0, "ocr_layout": 1, "embed": 2}
    ENGINE_RANK = {"docflow_preflight": 0, "docflow_docling": 1, "docflow_embed": 2}

    def __init__(
        self,
        work_dir: Path,
        *,
        use_docling: bool = True,
        use_neural: bool = True,
        embed_model: str = "intfloat/multilingual-e5-small",
        device: str = "cuda",
        docling_model_vram_mb: int = 650,
        docling_workspace_vram_mb: int = 350,
        embed_model_vram_mb: int = 520,
        embed_workspace_vram_mb: int = 220,
        resource_manager: ResourceManager | None = None,
        enable_checkpoints: bool = True,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.artifact_dir = self.work_dir / "artifacts"
        self.checkpoint_dir = self.work_dir / "checkpoints"
        self.use_docling = use_docling
        self.use_neural = use_neural
        self.embed_model = embed_model
        self.device = device
        self.docling_model_vram_mb = docling_model_vram_mb
        self.docling_workspace_vram_mb = docling_workspace_vram_mb
        self.embed_model_vram_mb = embed_model_vram_mb
        self.embed_workspace_vram_mb = embed_workspace_vram_mb
        self.resource_manager = resource_manager or ResourceManager(probe=AutoSystemProbe())
        self.enable_checkpoints = enable_checkpoints

    def build_graph(self, items: list[IngestionItem]) -> TaskGraph:
        tasks: list[TaskSpec] = []
        timeline = 0
        for item in items:
            preflight_id = f"preflight::{item.doc_id}"
            parse_id = f"parse::{item.doc_id}"
            embed_id = f"embed::{item.doc_id}"

            tasks.append(
                TaskSpec(
                    id=preflight_id,
                    engine="docflow_preflight",
                    model="pymupdf-v1",
                    stage="preflight",
                    depends_on=(),
                    resources=ResourceSpec(vram_mb=0, ram_mb=128, device="cpu"),
                    timeline_index=timeline,
                    estimated_load_sec=0.05,
                    input_fingerprints={"pdf_sha256": item.sha256},
                    payload={
                        "doc_id": item.doc_id,
                        "pdf_path": str(item.pdf_path),
                        "force_ocr": item.force_ocr,
                    },
                )
            )
            timeline += 1

            docling_res = (
                ResourceSpec(
                    vram_mb=self.docling_model_vram_mb,
                    model_vram_mb=self.docling_model_vram_mb,
                    workspace_vram_mb=self.docling_workspace_vram_mb,
                    ram_mb=512,
                    device="cuda",
                )
                if self.device == "cuda"
                else ResourceSpec(vram_mb=0, ram_mb=512, device="cpu")
            )
            tasks.append(
                TaskSpec(
                    id=parse_id,
                    engine="docflow_docling",
                    model="docling-layout-ocr-v1",
                    stage="ocr_layout",
                    depends_on=(preflight_id,),
                    resources=docling_res,
                    timeline_index=timeline,
                    estimated_load_sec=4.5,
                    input_fingerprints={"pdf_sha256": item.sha256},
                    payload={
                        "doc_id": item.doc_id,
                        "pdf_path": str(item.pdf_path),
                        "always_docling": item.always_docling,
                    },
                )
            )
            timeline += 1

            embed_res = (
                ResourceSpec(
                    vram_mb=self.embed_model_vram_mb,
                    model_vram_mb=self.embed_model_vram_mb,
                    workspace_vram_mb=self.embed_workspace_vram_mb,
                    ram_mb=384,
                    device="cuda",
                )
                if self.device == "cuda"
                else ResourceSpec(vram_mb=0, ram_mb=384, device="cpu")
            )
            tasks.append(
                TaskSpec(
                    id=embed_id,
                    engine="docflow_embed",
                    model=self.embed_model if self.use_neural else "hash-v1",
                    stage="embed",
                    depends_on=(parse_id,),
                    resources=embed_res,
                    timeline_index=timeline,
                    estimated_load_sec=2.5,
                    input_fingerprints={"pdf_sha256": item.sha256},
                    payload={"doc_id": item.doc_id},
                )
            )
            timeline += 1

        return TaskGraph(tasks)

    def _make_policy(self, policy_name: str) -> SchedulerPolicy:
        if policy_name == "sequential":
            return SequentialPolicy()
        if policy_name == "stage_batching":
            return StageBatchingPolicy(stage_rank=self.STAGE_RANK, engine_rank=self.ENGINE_RANK)
        if policy_name == "resource_aware":
            return ResourceAwarePolicy()
        raise ValueError(f"Unsupported GPUFlow policy: {policy_name}")

    def run_batch(
        self,
        items: list[IngestionItem],
        *,
        policy_name: str = "resource_aware",
        job_id: str = "docflow-ingest",
        cancel_check: Callable[[], bool] | None = None,
        telemetry_path: Path | None = None,
    ) -> tuple[ExecutionReport, GPUFlowBatchSummary]:
        graph = self.build_graph(items)
        policy = self._make_policy(policy_name)

        probe_ref = getattr(self.resource_manager, "probe", None)
        stateful = probe_ref if hasattr(probe_ref, "allocate_model") else None

        engines: dict[str, EngineAdapter] = {
            "docflow_preflight": DocFlowPreflightAdapter(self.artifact_dir),
            "docflow_docling": DocFlowDoclingAdapter(
                self.artifact_dir,
                use_docling=self.use_docling,
                stateful_probe=stateful,
                model_vram_mb=self.docling_model_vram_mb,
            ),
            "docflow_embed": DocFlowEmbedAdapter(
                self.artifact_dir,
                use_neural=self.use_neural,
                device=self.device if self.use_neural else None,
                stateful_probe=stateful,
                model_vram_mb=self.embed_model_vram_mb,
            ),
        }
        checkpoints = StageCheckpointStore(self.checkpoint_dir) if self.enable_checkpoints else None
        telemetry = TelemetryRecorder(jsonl_path=telemetry_path)

        runner = ExecutionRunner(
            engines=engines,
            policy=policy,
            resources=self.resource_manager,
            checkpoints=checkpoints,
            telemetry=telemetry,
            job_id=job_id,
        )
        report = runner.run(graph, cancel_check=cancel_check)
        for adapter in engines.values():
            for model in list(getattr(adapter, "loaded_models", set())):
                adapter.unload(model)

        summary = GPUFlowBatchSummary(
            policy=report.policy,
            status=report.status,
            gpuflow_version=gpuflow.__version__,
            wall_sec=round(report.wall_sec, 4),
            model_loads=report.model_loads,
            model_switches=report.model_switches,
            model_unloads=report.model_unloads,
            cache_hits=report.cache_hits,
            completed_tasks=len(report.completed_tasks),
            failed_tasks=dict(report.failed_tasks),
            cancelled_tasks=list(report.cancelled_tasks),
            execution_order=list(report.execution_order),
            telemetry_path=str(telemetry_path) if telemetry_path else None,
        )
        return report, summary
