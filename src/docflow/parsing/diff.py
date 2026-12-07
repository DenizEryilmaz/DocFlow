"""Pure structural and numeric diffing between two parsed element lists or packages (zero RAG dependency)."""

from __future__ import annotations

from decimal import Decimal
import re
from uuid import UUID

from pydantic import Field

from docflow.core.canonical import normalize_unicode_punctuation
from docflow.domain.models import EvidenceElement, StrictModel


class DiffEntry(StrictModel):
    change_type: str  # "added" | "removed" | "modified"
    key: str
    section_path: list[str] = Field(default_factory=list)
    before_text: str | None = None
    after_text: str | None = None
    before_numeric: Decimal | None = None
    after_numeric: Decimal | None = None
    unit: str | None = None
    before_evidence_id: UUID | None = None
    after_evidence_id: UUID | None = None
    before_page: int | None = None
    after_page: int | None = None


_LEADING_TECH_CODE_RE = re.compile(
    r"^[A-ZÇĞİÖŞÜ]{2,8}[-_/]\d{2,6}(?:[-_/][A-Z0-9]{1,8}|[A-Z]{1,4})?\s+",
    re.IGNORECASE,
)


def build_element_diff_map(elements: list[EvidenceElement]) -> dict[str, EvidenceElement]:
    out: dict[str, EvidenceElement] = {}
    sec_counters: dict[tuple[str, str], int] = {}
    for el in elements:
        if el.element_type == "table":
            continue
        sec = "/".join(el.section_path)
        if el.element_type == "table_cell" and el.table_cell is not None:
            tc = el.table_cell
            if tc.col_index == 0 and tc.row_headers and tc.raw_value == tc.row_headers[0]:
                continue
            norm_row_hdrs = [
                _LEADING_TECH_CODE_RE.sub("", normalize_unicode_punctuation(rh)).strip() or rh
                for rh in tc.row_headers
            ]
            r_hdr = "/".join(norm_row_hdrs) or f"row_{tc.row_index}"
            c_hdr = "/".join(tc.col_headers) or f"col_{tc.col_index}"
            out[f"cell::{sec}::{r_hdr}::{c_hdr}"] = el
        elif el.element_type in ("paragraph", "list_item", "heading"):
            if not el.raw_text.strip():
                continue
            idx = sec_counters.get((el.element_type, sec), 0)
            sec_counters[(el.element_type, sec)] = idx + 1
            out[f"{el.element_type}::{sec}::#{idx}"] = el
    return out


def diff_element_lists(
    base_elements: list[EvidenceElement],
    target_elements: list[EvidenceElement],
) -> list[DiffEntry]:
    base_map = build_element_diff_map(base_elements)
    target_map = build_element_diff_map(target_elements)
    all_keys = sorted(set(base_map.keys()) | set(target_map.keys()))
    changes: list[DiffEntry] = []

    for k in all_keys:
        b = base_map.get(k)
        t = target_map.get(k)
        if b is None and t is not None:
            changes.append(
                DiffEntry(
                    change_type="added",
                    key=k,
                    section_path=t.section_path,
                    after_text=t.raw_text,
                    after_numeric=t.table_cell.numeric_value if t.table_cell else None,
                    unit=t.table_cell.unit if t.table_cell else None,
                    after_evidence_id=t.evidence_id,
                    after_page=t.page_number,
                )
            )
        elif b is not None and t is None:
            changes.append(
                DiffEntry(
                    change_type="removed",
                    key=k,
                    section_path=b.section_path,
                    before_text=b.raw_text,
                    before_numeric=b.table_cell.numeric_value if b.table_cell else None,
                    unit=b.table_cell.unit if b.table_cell else None,
                    before_evidence_id=b.evidence_id,
                    before_page=b.page_number,
                )
            )
        elif b is not None and t is not None:
            b_num = b.table_cell.numeric_value if b.table_cell else None
            t_num = t.table_cell.numeric_value if t.table_cell else None
            b_unit = b.table_cell.unit if b.table_cell else None
            t_unit = t.table_cell.unit if t.table_cell else None
            if b.normalized_text != t.normalized_text or b_num != t_num or b_unit != t_unit:
                changes.append(
                    DiffEntry(
                        change_type="modified",
                        key=k,
                        section_path=t.section_path,
                        before_text=b.raw_text,
                        after_text=t.raw_text,
                        before_numeric=b_num,
                        after_numeric=t_num,
                        unit=t_unit or b_unit,
                        before_evidence_id=b.evidence_id,
                        after_evidence_id=t.evidence_id,
                        before_page=b.page_number,
                        after_page=t.page_number,
                    )
                )
    return changes
