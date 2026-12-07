<div align="center">

# DocFlow

**Document preparation for RAG**

Turn PDFs and images into reusable packages with text, tables, page coordinates, and quality flags. Inspect the result in a browser or send it to [RagFlow](https://github.com/DenizEryilmaz/RagFlow) over HTTP.

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg?logo=python&logoColor=white)](./pyproject.toml)
[![CI](https://github.com/DenizEryilmaz/DocFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/DocFlow/actions/workflows/ci.yml)

[Quick Start](#quick-start) · [Processing Profiles](#processing-profiles) · [Package Contract](#package-contract) · [Benchmarks](#benchmarks) · [API](#api)

</div>

## What DocFlow does

- **Extracts document structure.** Keeps reading order, section paths, physical page numbers, and bounding boxes where available. Table cells can carry row and column context, values, and units.
- **Makes extraction quality visible.** Records the parser route and flags pages that need review. The inspection UI lets you open the source page alongside the extracted elements.
- **Publishes a package that downstream systems can verify.** Exports elements and chunks as NDJSON, with SHA-256 digests in the manifest. Revision metadata is optional for technical manuals and other versioned documents.

```mermaid
flowchart LR
    A["PDF / PNG / JPEG"] --> B["DocFlow · layout and OCR"]
    B --> C["Manifest + elements + chunks"]
    B --> D["Page preview and quality flags"]
    C -->|"HTTP"| E["RagFlow · retrieval and citations"]
```

<details>
<summary>Türkçe özet</summary>

DocFlow, PDF ve görselleri RAG sisteminin kullanabileceği belge paketlerine dönüştürür. Metni, tablo hücrelerini, sayfa numaralarını ve mevcut koordinatları birlikte taşır. İnsan kontrolü gerektiren sayfaları işaretler. Revizyon bilgisi isteğe bağlıdır. Hazır paketleri RagFlow HTTP üzerinden okuyup indeksleyebilir.

</details>

## Quick Start

### 1. Run the local demo

Requires **Python 3.12+**. The demo prepares six synthetic PDFs using the `fast` profile. It runs on CPU and needs no database service or model downloads.

```powershell
git clone https://github.com/DenizEryilmaz/DocFlow.git
cd DocFlow
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python scripts/seed_demo.py
```

On Linux or macOS, activate the environment with `source .venv/bin/activate`.

Open [Swagger UI](http://127.0.0.1:14000/docs) to explore the API. For the optional inspection UI, use **Node.js 22** and run the following from the repository root. Build the UI before starting the demo server, or restart the server after the build.

```powershell
cd frontend
npm ci
npm run build
cd ..
```

Then open the [inspection UI](http://127.0.0.1:14000/).

### 2. Inspect a prepared package

Run this in a second PowerShell terminal while the demo is running.

```powershell
$docFlow = "http://127.0.0.1:14000"
$docHeaders = @{ Authorization = "Bearer dev-tenant-a-admin" }
$source = (Invoke-RestMethod "$docFlow/v1/sources" -Headers $docHeaders).items |
    Where-Object latest_package_id |
    Select-Object -First 1
$manifest = Invoke-RestMethod "$docFlow/v1/packages/$($source.latest_package_id)" -Headers $docHeaders
$manifest | Format-Table schema_version, profile, page_count, quality_status
$manifest.files | Format-Table filename, record_count, sha256 -AutoSize
```

To process your own PDF, use `POST /v1/sources` in Swagger UI with a multipart file, then submit `{"profile":"fast"}` to the source's processing-jobs endpoint. Poll the job until it succeeds and open its `package_url`.

## Processing Profiles

| Profile | How it works | Use it for |
| --- | --- | --- |
| `fast` | Native PDF text and table extraction via PyMuPDF | Digital PDFs and a CPU-only first pass |
| `docling` | Docling layout and OCR pipeline | Scanned pages and documents that need OCR |
| `adaptive` | Starts with native extraction and routes selected pages to Docling | Collections that mix native text and pages that need OCR |

Install the optional Docling dependencies with `python -m pip install -e ".[parsing]"`. Review `needs_review_pages` and the page preview when extraction is incomplete.

## Package Contract

| Output | What it carries |
| --- | --- |
| Package manifest | `docflow.package.v1` schema, source and file digests, parser and profile, per-page routing, quality status, and optional revision metadata |
| `elements.jsonl` | One record per element with original text, reading order, page, section, bounding box when available, and table context |
| `chunks.jsonl` | Text to index, linked to its source `element_ids`, page numbers, and quality flags |

Consumers can verify the file digests before import and use `quality_status` to route uncertain packages for review. See the [HTTP consumer example](./examples/rag_consumer.py) or the [RagFlow quick start](https://github.com/DenizEryilmaz/RagFlow#quick-start).

## Benchmarks

On **180 original OCRTurk pages**, the PyMuPDF fast path reached **0.846 mean token F1** and **0.944 Turkish diacritic recall**. Token F1 fell to **0.729 on hard pages**. [Full OCRTurk report](./benchmarks/runs/external_ocrturk/summary.json)

A separate comparison used **18 OCRTurk pages and one synthetic rasterized scan**. Token F1 measures text overlap. The table cell column counts extracted cells with context.

| Profile | Mean token F1 | Cells with context | Total time |
| --- | ---: | ---: | ---: |
| `fast` | 0.764 | 179 | 28.0 s |
| `docling` | 0.770 | 308 | 77.6 s |
| `adaptive` | 0.842 | 210 | 45.4 s |

The timings come from one run. On the rasterized page, `fast` produced no text and both OCR-capable profiles reached 1.00 token F1. [Comparison report](./benchmarks/runs/stage4a_ocrturk_3way/summary.json) · [Benchmark script](./benchmarks/run_ext_ocrturk_3way.py)

## API

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/sources` | Upload a PDF, PNG, or JPEG |
| `GET /v1/sources` | List accessible sources and their latest packages |
| `POST /v1/sources/{source_id}/processing-jobs` | Start document processing |
| `GET /v1/processing-jobs/{job_id}` | Check progress and get the resulting package ID |
| `GET /v1/packages/{package_id}` | Read the manifest |
| `GET /v1/packages/{package_id}/files/{filename}` | Download elements or chunks |
| `GET /v1/sources/{source_id}/pages/{page_number}/preview` | Render the physical page as a PNG |

[OpenAPI specification](./docs/openapi.v1.json) · [Developer guide](./docs/developer-guide.md)

## Development Status

The current runtime stores package files on disk and keeps the source, job, and package catalog in process memory. Restarting the API loses that catalog. Before exposing the API beyond localhost, configure an explicit `DOCFLOW_TOKENS_FILE` and set `DOCFLOW_LOCAL_DEV=0`.

Run the local tests with `python -m pytest` after installing `.[dev]`.

## License

Apache 2.0 for DocFlow source code. PyMuPDF has separate AGPL or commercial license terms. [Repository license](./LICENSE) · [Dependency licenses](./docs/licenses.md)
