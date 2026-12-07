# Changelog

All notable changes to **DocFlow** are documented in this file.

## [0.2.0] - 2026-12-07

### Added (M0–M6 Complete)
- **M0 (Baseline & Contract):** Architecture Decision Records (`ADR-001..005`), license & security policies, synthetic TR/EN mini-corpus, CPU baseline benchmark (`m0_baseline`).
- **M1 (Domain, Persistence, Jobs, Snapshots, ACL, Upload Security):**
  - Strict Pydantic v2 domain models, canonical SHA-256 JSON, Unicode soft-hyphen normalization, suffix-preserving technical identifier extractor, and `Decimal` unit normalization.
  - Pre-retrieval `RevisionApplicabilityResolver` supporting `current`, `as_of`, `revision`, `compare`, transitive supersession with cycle guard, `needs_context`, and `conflict`.
  - `InMemoryRepository` and live `asyncpg` PostgreSQL 16 repository (`FOR UPDATE SKIP LOCKED`, `pg_advisory_xact_lock`, Alembic migration `001_docflow_core.py`, atomic `IndexSnapshot` publishing, hard deletion cascade).
  - `UploadGuard` (magic bytes, `/JavaScript`/`/Launch`/`/RichMedia`/`/XFA` block, pixel-bomb and path traversal guards).
  - FastAPI v1 service with shared `core/runtime.py`, `lifespan`, real `/readyz`, and `DOCFLOW_LOCAL_DEV` token gating.
- **M2 (Docling + OCR, Hybrid Qdrant RRF, Neural Embeddings, Reranker, E1–E3):**
  - `DoclingLayoutOCRAdapter` (Docling + TableFormer + RapidOCR), `LayoutAwareChunker`, `AdaptiveDocumentParser`.
  - Live Qdrant `QdrantHybridSearchIndex` (Dense `intfloat/multilingual-e5-small` + Sparse BM25 `Modifier.IDF` + Exact-ID `Prefetch` + `Fusion.RRF`), `CrossEncoderReranker` (`mmarco-mMiniLMv2-L12-H384-v1`), and `EvidenceContextAssembler`.
  - Expanded 6-family, 17-PDF M2 corpus and live E1/E2/E3 benchmark results.
- **M3 (Typed Client, MCP Tools, React UI, E4/E7):**
  - Typed `DocFlowClient`, `ReadOnlyMCPTools`, AgentFlow contract tests (`tests/contract/test_agentflow_consumer.py`), and E4/E7 benchmark harness.
  - React 19 + TypeScript + Vite interactive Evidence & Revision Compare UI (`docflow/frontend/`) and one-command local demo seeder (`scripts/seed_demo.py`).
- **M4 (GPUFlow v0.3.0 Integration & E5):**
  - Real `DocFlowPreflightAdapter`, `DocFlowDoclingAdapter`, `DocFlowEmbedAdapter`, and `GPUFlowIngestionOrchestrator` with `StageCheckpointStore` and `TelemetryRecorder`.
  - E5 RTX 5060 scheduling benchmark comparing `sequential`, `stage_batching`, and `resource_aware` policies.
- **M5 (Local Ollama + Opt-In Free-Tier Cloud Providers, Security & Observability, E6):**
  - `OllamaAnswerProvider` (`gemma4:e4b-it-qat`), `GeminiFreeProvider`, `GroqFreeProvider`, `ProviderResponseCache`, prompt-injection-hardened `build_grounded_prompt()`, and `verify_provider_claims()`.
  - Privacy-safe `DocFlowTracer` (OpenTelemetry-compatible + JSONL sink with automatic secret/raw-text redaction).
  - Security test suite (`tests/security/test_providers_and_injection.py`) and E6 benchmark.
- **M6 (Release Readiness):**
  - Exported `docs/openapi.v1.json`, GitHub Actions CI matrix (`.github/workflows/ci.yml`), updated `README.md`, `CHANGELOG.md`, and `docs/developer-guide.md`.
