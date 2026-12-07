"""Run a self-contained local DocFlow packaging demo server seeded with the M2 synthetic corpus.

Usage:
    python scripts/seed_demo.py [--host 127.0.0.1] [--port 14000]

Requires the frontend build (`docflow/frontend/dist`) to serve the interactive UI at `/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import uvicorn

from docflow.api.app import DEFAULT_DEV_TOKENS, create_app
from docflow.packaging.service import SourcePackageService
from fixtures.generate_m2_corpus import M2_DOCS_DIR, generate_m2_corpus


def build_seeded_demo_app(work_dir: Path):
    generate_m2_corpus()
    pkg_service = SourcePackageService(storage_dir=work_dir / "packages")
    principal = DEFAULT_DEV_TOKENS["dev-tenant-a-admin"]

    for pdf_path in sorted(M2_DOCS_DIR.glob("*.pdf"))[:6]:
        src, _ = pkg_service.register_source(
            principal=principal,
            filename=pdf_path.name,
            content=pdf_path.read_bytes(),
            classification="internal",
        )
        job, _ = pkg_service.create_processing_job(
            principal=principal,
            source_id=src.source_id,
            profile="fast",
        )
        pkg_service.execute_job(job.job_id)

    return create_app(token_registry=DEFAULT_DEV_TOKENS, package_service=pkg_service)


def main() -> None:
    parser = argparse.ArgumentParser(description="Start a seeded local DocFlow packaging demo server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=14000)
    parser.add_argument("--work-dir", type=Path, default=ROOT / ".demo_state")
    args = parser.parse_args()

    app = build_seeded_demo_app(args.work_dir)
    print(f"DocFlow packaging demo ready at http://{args.host}:{args.port}/ (token: dev-tenant-a-admin)")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
