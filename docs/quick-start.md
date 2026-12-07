# DocFlow quick start

[Back to DocFlow](../README.md) · [OpenAPI specification](./openapi.v1.json)

## Run the demo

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

Install the optional Docling dependencies with `python -m pip install -e ".[parsing]"`. Layout and OCR inference run locally. Docling can download model assets on first use. [Docling model setup](https://docling-project.github.io/docling/usage/advanced_options/#model-prefetching-and-offline-usage) Review `needs_review_pages` and the page preview when extraction is incomplete.

## Package Contract

| Output | What it carries |
| --- | --- |
| Package manifest | `docflow.package.v1` schema, source and file digests, parser and profile, per-page routing, quality status, and optional revision metadata |
| `elements.jsonl` | One record per element with original text, reading order, page, section, bounding box when available, and table context |
| `chunks.jsonl` | Text to index, linked to its source `element_ids`, page numbers, and quality flags |

Consumers can verify the file digests before import and use `quality_status` to route uncertain packages for review. See the [HTTP consumer example](../examples/rag_consumer.py) or the [RagFlow quick start](https://github.com/DenizEryilmaz/RagFlow/blob/main/docs/quick-start.md).

## Development

Run `python -m pytest` after installing `.[dev]`. Before exposing the API beyond localhost, configure an explicit `DOCFLOW_TOKENS_FILE` and set `DOCFLOW_LOCAL_DEV=0`.
