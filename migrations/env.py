"""Alembic migration environment for DocFlow PostgreSQL database."""
from __future__ import annotations

import asyncio
import os
from sqlalchemy import pool
from sqlalchemy.ext.asyncio import create_async_engine
from alembic import context


def _async_url() -> str:
    raw = os.environ["DOCFLOW_DATABASE_URL"]
    if raw.startswith("postgresql://"):
        return "postgresql+asyncpg://" + raw[len("postgresql://") :]
    return raw


def _run_migrations(connection) -> None:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def _run_async() -> None:
    engine = create_async_engine(_async_url(), poolclass=pool.NullPool)
    async with engine.connect() as conn:
        await conn.run_sync(_run_migrations)
    await engine.dispose()


asyncio.run(_run_async())
