"""Shared rules for preserving the context of extracted table values."""

from __future__ import annotations

from decimal import Decimal
import re

from docflow.core.canonical import parse_numeric_with_unit


_TRAILING_NOTE = re.compile(r"\s+\(([^()\d]+)\)$")
_HEADER_UNIT = re.compile(r"\(([^()]+)\)\s*$")


def row_label_width(headers: list[str]) -> int:
    """Find the span of a leading header such as a merged 'Devices' label."""
    if not headers or not headers[0]:
        return 1
    return next((i for i, header in enumerate(headers[1:], 1) if header and header != headers[0]), 1)


def parse_cell_number(
    raw_value: str, column_header: str,
) -> tuple[Decimal | None, str | None, Decimal | None, str | None, str | None]:
    """Read a scalar and inherit a recognized unit from its header if needed."""
    note = _TRAILING_NOTE.search(raw_value)
    value = raw_value[:note.start()] if note else raw_value
    number, unit, canonical, canonical_unit = parse_numeric_with_unit(value)
    if number is None:
        return None, None, None, None, None

    header_unit = _HEADER_UNIT.search(column_header)
    if unit is None and header_unit is not None:
        candidate = parse_numeric_with_unit(f"{number:f} {header_unit[1].strip()}")
        if candidate[3] is not None:
            number, unit, canonical, canonical_unit = candidate
    return number, unit, canonical, canonical_unit, note[1].strip() if note else None
