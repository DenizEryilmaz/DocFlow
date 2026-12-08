<div align="center">

# DocFlow

**Local document preparation for RAG**

Turn PDFs and images into reusable packages with text, tables, page coordinates, and quality flags. Inspect the output alongside the original page or send it to [RagFlow](https://github.com/DenizEryilmaz/RagFlow) over HTTP.

[![License](https://img.shields.io/badge/License-Apache_2.0-f59e0b.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776ab.svg?logo=python&logoColor=white)](./pyproject.toml)
[![CI](https://github.com/DenizEryilmaz/DocFlow/actions/workflows/ci.yml/badge.svg)](https://github.com/DenizEryilmaz/DocFlow/actions/workflows/ci.yml)

[Quick Start](./docs/quick-start.md) · [Architecture](#architecture) · [Benchmarks](#benchmarks) · [OpenAPI](./docs/openapi.v1.json)

</div>

## What DocFlow does

- **Preserves document structure.** Extracts text and tables with reading order, section paths, physical page numbers, and bounding boxes where available.
- **Runs on your machine.** PyMuPDF handles native PDFs on CPU. Docling adds local layout analysis and OCR for scanned or complex pages. No LLM or cloud API is required for document preparation.
- **Publishes verifiable packages.** The manifest records SHA-256 digests and pages that need review. The NDJSON files preserve links between searchable text and source elements. Revision metadata is optional.

## Architecture

```mermaid
flowchart LR
    A["PDF / PNG / JPEG"] --> B["DocFlow"]
    B --> C["PyMuPDF · native extraction"]
    B --> D["Docling · local layout and OCR"]
    C --> E["Elements, chunks and manifest"]
    D --> E
    E --> F["Inspection UI"]
    E -->|"HTTP package API"| G["RagFlow · retrieval and answers"]
```

<details>
<summary>Türkçe özet</summary>

DocFlow PDF ve görselleri yerelde işleyerek RAG için belge paketlerine dönüştürür. Metinle birlikte tablo bağlamını, sayfa numaralarını ve mevcut koordinatları taşır. Dijital PDF’lerde PyMuPDF, taranmış sayfalarda Docling OCR kullanılabilir. Belgeyi hazırlamak için LLM veya bulut API’si gerekmez.

</details>

## Benchmarks

On 180 original OCRTurk pages, PyMuPDF reached **0.846 mean token F1** and **0.944 Turkish diacritic recall**. A separate comparison covers the speed and extraction trade-offs between the native, Docling, and adaptive profiles. [Full OCRTurk report](./benchmarks/runs/external_ocrturk/summary.json) · [Profile comparison](./benchmarks/runs/stage4a_ocrturk_3way/summary.json)

The optional **GPUFlow adapter** coordinates CPU preflight, Docling, and downstream embeddings. Both policies completed 51 tasks and 141 CUDA embeddings on the same 17 synthetic PDFs on an RTX 5060.

| Policy | Model switches | Elapsed time | Peak PyTorch allocation |
| --- | ---: | ---: | ---: |
| Sequential | 33 | 185.94 s | 1,109.36 MiB |
| Resource-aware | **1** | **65.08 s** | **933.21 MiB** |

Each policy ran once. The RapidOCR stage used CPU, and the earlier OCRTurk experiment measures extraction accuracy separately. [Benchmark method, raw reports, and reproduction command](./docs/benchmark-methodology.md#gpu-scheduling-e5)

## Documentation

- [Quick start](./docs/quick-start.md) for the CPU demo, inspection UI, processing profiles, package format, and settings.
- [OpenAPI specification](./docs/openapi.v1.json) and [HTTP consumer example](./examples/rag_consumer.py) for integration.

The current API writes package files to disk and keeps its catalog in process memory. A restart loses the catalog.

## License

Apache 2.0 for DocFlow source code. PyMuPDF has separate AGPL or commercial license terms. [Repository license](./LICENSE) · [Dependency licenses](./docs/licenses.md)
