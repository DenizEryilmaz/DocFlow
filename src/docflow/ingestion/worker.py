"""Standalone background package-processing worker loop for DocFlow."""

from __future__ import annotations

import asyncio
import logging
import os
import socket

from docflow.core.runtime import build_runtime_from_env


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    worker_id = os.getenv("DOCFLOW_WORKER_ID", f"worker-{socket.gethostname()}-{os.getpid()}")
    runtime = await build_runtime_from_env()
    ps = runtime.package_service

    logging.info("DocFlow packaging worker started: %s", worker_id)
    try:
        while True:
            queued_ids = [j.job_id for j in ps._jobs.values() if j.status == "queued"]
            if not queued_ids:
                await asyncio.sleep(1.0)
                continue
            for jid in queued_ids:
                done = ps.execute_job(jid)
                logging.info("Processed job %s -> %s", done.job_id, done.status)
    finally:
        await runtime.close()


if __name__ == "__main__":
    asyncio.run(main())
