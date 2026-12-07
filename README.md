<div align="center">

# DocFlow

### Deterministic Pre-RAG Document Preparation, Adaptive Layout/OCR & Versioned Packaging Service

Turn native, scanned, and mixed Turkish/English technical PDFs and single-page images into verifiable, immutable document packages (`manifest.json` + `elements.jsonl` + `chunks.jsonl`) anchored to physical pages, layout bounding boxes, and structured table cells — with zero embedding model or vector database lock-in.

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12+-3776ab.svg?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.120+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-19-61dafb.svg?logo=react&logoColor=111)](https://react.dev/)
[![CI](https://github.com/DenizEryilmaz/DocFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/DocFlow/actions/workflows/ci.yml)

[Why DocFlow?](#why-docflow) •
[Key Features](#key-features) •
[Architecture](#architecture) •
[Empirical Benchmarks & 8 GB Reality](#empirical-benchmarks--8-gb-reality) •
[Quick Start](#quick-start) •
[API & Package Contract](#api--package-contract) •
[Project Structure](#project-structure) •
[Third-Party Licenses](#third-party-engine--model-licenses) •
[Roadmap](#roadmap)

</div>

---

## Why DocFlow?

Most RAG pipelines entangle **document extraction**, **OCR**, **chunking**, **embeddings**, and **vector indexing** inside one opaque loop. Every time you switch an embedding model, tune a retrieval index, or debug a hallucinated table number, you either re-run expensive OCR across thousands of pages or lose the link back to the physical source page.

**DocFlow** cleanly separates **pre-RAG document preparation** from downstream indexing and retrieval:

1. **Upload & Validate** (`POST /v1/sources`) — strict magic-byte, decompression-bomb, and active-PDF (`/JavaScript`, `/Launch`, `/XFA`) security guards.
2. **Profile & Route Per Page** — fast native text & table extraction (`PyMuPDF`) on clean digital pages, escalating only scanned, garbled-glyph, or complex multi-table/diagram pages to `Docling` + `TableFormer` + `RapidOCR`.
3. **Inspect & Publish Atomically** — side-by-side physical page preview (`image/png`) + extracted structure + explicit page-level `quality_status` (`ready` vs `needs_review`), published as an immutable **`docflow.package.v1`** bundle consumed over HTTP by **[RagFlow](https://github.com/DenizEryilmaz/RagFlow)** or any custom RAG pipeline.

<details>
<summary><strong>Türkçe Özet için tıklayın</strong></summary>

<br />

**DocFlow**, PDF (dijital, taranmış ve karma) ile tek sayfalık görselleri (PNG/JPEG) arama ve RAG sistemlerine hazırlayan **Apache-2.0** lisanslı deterministik bir belge hazırlama ve paketleme servisidir. İçerisinde vektör veritabanı (Qdrant), embedding modeli veya LLM barındırmaz; her sayfayı analiz ederek basit sayfalarda hızlı yerel çıkarım (`PyMuPDF`), taranmış veya karmaşık tablolu sayfalarda ise `Docling + TableFormer + RapidOCR` yolunu seçer.

Üretilen her parça ve tablo hücresi fiziksel sayfaya, okuma sırasına, bölüm yoluna (`section_path`), koordinat kutusuna (`bbox`) ve kalite durumuna (`ready` | `needs_review`) bağlanarak değişmez **`docflow.package.v1`** (`manifest.json`, `elements.jsonl`, `chunks.jsonl`) paketi olarak yayımlanır. **[RagFlow](https://github.com/DenizEryilmaz/RagFlow)** bu paketleri yalnızca HTTP üzerinden tüketir; embedding modeli değiştiğinde PDF'ler yeniden OCR edilmez.

</details>

---

## Key Features

### Adaptive Parsing & Structural Fidelity
- **Per-Page Preflight & Routing (`fast` | `adaptive` | `docling`):** Evaluates character density, replacement-character ratio, image coverage, detected tables, and vector complexity per page, recording the chosen parser tier and reason in `manifest.json`.
- **Unified Element & Atomic Table Model:** Normalizes native and OCR outputs into 1-based physical `page_number`, separate `printed_page_label`, `reading_order`, hierarchical `section_path`, `BoundingBox` (`pdf_points_top_left` + rotation), and structured `TableCellData` (`row_headers`, `col_headers`, verified `Decimal` value, canonical unit, and preservation of variant suffixes like `AX-200A != AX-200`).
- **Explicit Quality Separation (`ready` vs `needs_review`):** A completed processing job never hides unreadable scans or empty extractions — low-confidence or empty pages are flagged per element and surfaced in `manifest.quality_status = "needs_review"` + `needs_review_pages` so downstream consumers can quarantine or flag them.

### Atomic Packaging, Security & Local Resource Control
- **Stage → Verify → Atomic Publish:** Output files (`elements.jsonl`, `chunks.jsonl`, `manifest.json`) are staged, checked for schema compliance, `chunk.element_ids` referential integrity, page bounds, and SHA-256 digests before atomic directory promotion. Failed re-processing preserves the last valid published package; concurrent `DELETE /v1/sources/{id}` blocks in-flight publication.
- **Hardened Upload & Tenant Isolation:** Bearer authentication, role/classification ACLs (`public`, `internal`, `confidential`, `restricted`), `Idempotency-Key` deduplication with `409 Conflict` detection, RFC 9457 `application/problem+json` errors (`403`, `404`, `409`, `413`, `415`, `422`), and `fsync` + `os.replace` SHA-256 blob storage.
- **[GPUFlow](https://github.com/DenizEryilmaz/GPUFlow) v0.3.0 Orchestration Support:** Optional DAG adapter (`docflow.integrations.gpuflow_adapter`) with zero GPU reservation on CPU preflight stages, explicit `load`/`unload` VRAM lifecycle, stage checkpoint resume, and `ResourceAwarePolicy` / `StageBatchingPolicy` scheduling.
- **Side-by-Side React 19 Inspection UI:** Upload documents, inspect rendered physical source pages next to extracted elements and quality warnings, and download versioned package files in one click — or run completely headless via REST.

---

## Architecture

```mermaid
flowchart LR
    Upload["PDF / PNG / JPEG<br/>POST /v1/sources"] --> Guard["UploadGuard & SHA-256 Store<br/>(Magic bytes, /JS block, ACL)"]
    Guard --> Preflight["Per-Page Preflight<br/>(Text density, glyphs, tables)"]
    Preflight -->|Clean digital page| Fast["PyMuPDF Native Path<br/>(Text, headings, vector tables)"]
    Preflight -->|Scanned / complex layout| Heavy["Docling + TableFormer + RapidOCR<br/>(Layout & OCR escalation)"]
    Fast --> Chunker["LayoutAwareChunker & Quality Gate<br/>(Section paths, table headers, bboxes)"]
    Heavy --> Chunker
    Chunker --> Publish["Atomic Package Publish<br/>(manifest.json + elements.jsonl + chunks.jsonl)"]
    Publish --> UI["React 19 Preview UI<br/>(Source PNG vs Extracted Structure)"]
    Publish -->|HTTP /v1/packages| RagFlow["RagFlow / Custom RAG Consumer<br/>(Own Embeddings & Vector Index)"]
```

---

## Empirical Benchmarks & 8 GB Reality

All measurements below were executed on real hardware (**Windows 11, 12-core CPU, 16 GB RAM, NVIDIA GeForce RTX 5060 8 GB VRAM**) and saved with reproducible scripts under `benchmarks/`.

### 1. Real-World Turkish PDF Extraction — `metunlp/ocrturk`
Evaluated on **OCRTurk** (180 human-verified real-world Turkish PDF pages across `easy`, `intermediate`, and `hard` layouts, including 42 table-containing pages) plus scanned engineering sheets:

- **Full 180-Page Fast Path Baseline (`PyMuPDF`, `61.47s` total):** `0.8459` mean Token F1 and **`0.9436` Turkish diacritic recall (`ç, ğ, ı, İ, ö, ş, ü`)** (`easy`: `0.9414`, `intermediate`: `0.8672`, `hard`: `0.7291`, 42 table pages: `0.7630`). ([summary](./benchmarks/runs/external_ocrturk/summary.json))
- **Fixed 19-Page 3-Way Comparison (6 `easy` + 6 `intermediate` + 6 `hard` + 1 rasterized scan):** ([summary](./benchmarks/runs/stage4a_ocrturk_3way/summary.json))

| Parsing Profile | Escalation Ratio | Mean Token F1 | Reading-Order Sim | Scanned Page F1 | `hard` Tier F1 | Wall Time | Peak Python Mem |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fast` (`PyMuPDF`)** | `0.00%` (0/19) | `0.7636` | `0.6084` | `0.0000` | `0.7780` | `27.98 s` | `10.91 MB` |
| **`docling` (`Always Docling+OCR`)** | `100.00%` (19/19) | `0.7701` | `0.7101` | `1.0000` | `0.6227` | `77.57 s` | `460.53 MB` |
| **`adaptive` *(Recommended)*** | **`36.84%` (7/19)** | **`0.8418`** | **`0.7131`** | **`1.0000`** | **`0.7826`** | **`45.44 s` *(-41.4%)* ** | **`107.69 MB` *(-76.6%)* ** |

### 2. Large-Scale Industrial Manual Throughput — `vidore/vidore_v3_industrial`
Parsed all **27 original public-release US Air Force technical PDFs (5,244 pages)** directly from raw PDFs (no pre-baked OCR): `5,038` text-bearing pages extracted with page bounding boxes in **`35.4–36.2s`**, automatically isolating `206` (`3.93%`) low-text/diagram pages for OCR review. ([summary](./benchmarks/runs/stage4b_vidore_v3_corrected/summary.json))

### 3. Multi-Stage GPU Scheduling — `GPUFlow v0.3.0` on RTX 5060
Under a constrained `1200 MB` VRAM cap where layout/OCR and downstream neural models cannot co-reside, `StageBatchingPolicy` and `ResourceAwarePolicy` reduced model switches from **`7 → 1` (-85.71%)** and makespan from **`53.77s → 15.91–16.64s` (-69.1% to -70.4%)** compared to document-by-document `SequentialPolicy`. ([summary](./benchmarks/runs/m4_e5_gpuflow/summary.json))

> [!TIP]
> **Honest 8 GB VRAM & 16 GB RAM Reality Check:**
> - **Why `adaptive` beat `always-docling` on both speed and F1:** Running full layout/OCR models on already-clean digital Turkish pages occasionally over-segments dense multi-column academic equations, whereas keeping clean digital pages on native extraction and escalating only scanned, garbled-font, or multi-table/vector-heavy pages achieved higher overall F1 (`0.8418` vs `0.7701`) at less than a quarter of the memory footprint.
> - **Where current heuristics hit limits:** Some `hard` PDFs contain embedded text layers (`char_count >= 25`) with corrupted custom font encodings or complex LaTeX equations that do not trigger replacement-character (`U+FFFD`) thresholds. For math-heavy or corrupted-glyph corpora, select `profile="docling"` explicitly.
> - **16 GB Host RAM Protection:** When running Windows 11 + Docker Desktop + PostgreSQL + Docling simultaneously on a 16 GB RAM host, `GPUFlow`'s live `NvidiaSmiProbe` / OS RAM probe intentionally rejects new heavy tasks with `TEMPORARY_PRESSURE` once free system RAM drops below its safety margin — preventing host OOM thrashing.

---

## Quick Start

### 1. Prerequisites

| Requirement | Notes |
|---|---|
| **Python 3.12+** | Core FastAPI packaging server & CLI scripts |
| **Node.js 20+** *(optional)* | Only needed when rebuilding the React 19 inspection UI (`frontend/`) |
| **Docling + RapidOCR** *(optional)* | Install `pip install -e ".[parsing]"` + `rapidocr-onnxruntime` for `adaptive` / `docling` OCR profiles; `fast` profile works out-of-the-box on pure CPU |

### 2. Install & Run Seeded Local Demo (No GPU, Qdrant, or Postgres Required)

```bash
git clone https://github.com/DenizEryilmaz/DocFlow.git
cd DocFlow

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -e ".[dev]"

# Optional: build the React 19 inspection UI
cd frontend && npm install && npm run build && cd ..

# Launch seeded demo server on http://127.0.0.1:14000
python scripts/seed_demo.py
```

Open **[http://127.0.0.1:14000](http://127.0.0.1:14000)** and use dev token `dev-tenant-a-admin` (enabled only in local dev mode).

### 3. Run Tests & Static Verification

```bash
# Static type checking (0 errors across 32 source files)
python -m mypy src --ignore-missing-imports

# Unit, security, and HTTP RAG-consumer contract tests
python -m pytest tests -v

# Export OpenAPI 3.1 specification to docs/openapi.v1.json
python scripts/export_openapi.py
```

---

## API & Package Contract

DocFlow exposes 9 focused HTTP endpoints ([OpenAPI v1 spec](./docs/openapi.v1.json)). Errors follow RFC 9457 `application/problem+json`.

| HTTP Operation | Purpose |
|---|---|
| `POST /v1/sources` | Upload PDF/PNG/JPEG (`multipart/form-data`) with `Idempotency-Key` (`201 Created` + `Location`; `409` on payload mismatch, `413`/`415`/`422` on security guard) |
| `GET /v1/sources` | Paginated list of authorized sources with `latest_package_id` and `latest_package_url` |
| `GET /v1/sources/{source_id}` | Source metadata, SHA-256, page count, classification, and active package link |
| `POST /v1/sources/{source_id}/processing-jobs` | Enqueue background extraction (`profile`: `fast` \| `adaptive` \| `docling`) (`202 Accepted` + `Location`) |
| `GET /v1/processing-jobs/{job_id}` | Poll job state (`queued`, `running`, `succeeded`, `failed`, `cancelled`) and resulting `package_url` |
| `GET /v1/packages/{package_id}` | Immutable `docflow.package.v1` `manifest.json` (`quality_status`, `needs_review_pages`, `page_routing`, file hashes) |
| `GET /v1/packages/{package_id}/files/{filename}` | Stream `elements.jsonl` or `chunks.jsonl` as `application/x-ndjson` |
| `GET /v1/sources/{source_id}/pages/{page_number}/preview` | Render 1-based physical source page preview (`image/png`) |
| `DELETE /v1/sources/{source_id}` | Revoke source, package, and preview access immediately and cancel in-flight publication (`204 No Content`) |

See [`examples/rag_consumer.py`](./examples/rag_consumer.py) for a complete reference HTTP consumer implementing SHA-256 verification, `needs_review` quarantine routing, idempotent package swap, and deletion reconciliation.

---

## Project Structure

```text
DocFlow/
├── src/docflow/
│   ├── api/app.py                  # FastAPI v1 packaging routes, RFC 9457 problem+json & static UI mount
│   ├── core/                       # Canonical SHA-256 JSON, TR/EN identifier & Decimal/unit normalizer, runtime
│   ├── domain/                     # Strict Pydantic v2 element/table/bbox models, RBAC ACL & revision resolver
│   ├── ingestion/                  # fsync + SHA-256 immutable blob store, job state machine & background worker
│   ├── integrations/               # Typed async DocFlowClient, GPUFlow v0.3.0 DAG adapter & redacted OTel tracer
│   ├── packaging/                  # SourcePackageService & docflow.package.v1 manifest/element/chunk builders
│   ├── parsing/                    # PyMuPDF preflight/native parser, Docling+RapidOCR adapter, chunker & diff
│   ├── persistence/                # InMemory & asyncpg PostgreSQL 16 catalog repositories
│   └── security/upload_guard.py    # Magic-byte, active-PDF (/JS, /Launch, /XFA) & pixel-bomb guards
├── frontend/                       # React 19 + TypeScript + Vite side-by-side page preview & package export UI
├── examples/rag_consumer.py        # Reference HTTP-only downstream RAG package consumer
├── scripts/                        # seed_demo.py & export_openapi.py
├── benchmarks/                     # Reproducible OCRTurk, ViDoRe V3, VersionQA & GPUFlow benchmark harnesses
├── tests/                          # Unit, security, Postgres integration & HTTP consumer contract tests
├── docs/                           # openapi.v1.json, ADRs, security policy, license audit & developer guide
├── compose.yaml                    # Local PostgreSQL 16 + API + Worker stack (127.0.0.1:14000)
└── LICENSE                         # Apache License 2.0
```

---

## Third-Party Engine & Model Licenses

DocFlow's own source code is licensed under the **Apache License 2.0** ([LICENSE](./LICENSE)). No third-party model weights are bundled in this repository. Review upstream dependency licenses before commercial redistribution:

| Component | Role in DocFlow | License | Notes |
|---|---|---|---|
| **DocFlow** *(this repo)* | Core packaging service & UI | **Apache-2.0** | Permissive open source |
| **Docling & Docling-Core** | Optional layout & `TableFormer` engine | **MIT** | Installed via `.[parsing]` extra |
| **RapidOCR** (`rapidocr-onnxruntime`) | Optional OCR backend | **Apache-2.0** | CPU/ONNX OCR inference |
| **PyMuPDF** (`fitz`) | PDF preflight, text/table fast path & PNG preview | **AGPL-3.0** *(or commercial)* | Isolated strictly inside `parsing/pdf_backend.py` & `packaging/service.py`; closed-source commercial redistribution requires an Artifex commercial license or swapping the backend (see [`docs/licenses.md`](./docs/licenses.md)) |
| **pypdf / Pillow / FastAPI / Pydantic** | Security checks, image bounds & HTTP API | **BSD / MIT** | Permissive open source |
| **[GPUFlow](https://github.com/DenizEryilmaz/GPUFlow)** | Optional local GPU DAG scheduler | **Apache-2.0** | Zero-dependency sibling library |

---

## Roadmap

- [x] `docflow.package.v1` immutable manifest + `elements.jsonl` + `chunks.jsonl` contract
- [x] Adaptive per-page routing (`PyMuPDF` fast path + `Docling` / `RapidOCR` escalation) validated on **OCRTurk**
- [x] Complete architectural decoupling of RAG indexing/synthesis into **[RagFlow](https://github.com/DenizEryilmaz/RagFlow)**
- [x] [GPUFlow](https://github.com/DenizEryilmaz/GPUFlow) v0.3.0 stage-batching & resource-aware adapter
- [ ] Pluggable `pdfium` / `pypdf` Apache/BSD-only rendering & text fast-path option as a drop-in alternative to `PyMuPDF`
- [ ] Optional local VLM escalation (`qwen3-vl:8b-instruct` via Ollama) for schematic diagrams and corrupted-CID math pages
- [ ] PostgreSQL-backed persistent `sources` / `packages` metadata table for multi-replica packaging workers

---

## Contributing

1. Fork the repository and create a feature branch (`git checkout -b feat/my-improvement`).
2. Verify static types and tests (`python -m mypy src --ignore-missing-imports && python -m pytest tests -v`).
3. Rebuild the UI if frontend files changed (`cd frontend && npm run build`) and open a Pull Request.

---

## License

Copyright © 2026 **Deniz Eryilmaz**.  
Licensed under the **Apache License, Version 2.0** — see the [LICENSE](./LICENSE) file for full details.
