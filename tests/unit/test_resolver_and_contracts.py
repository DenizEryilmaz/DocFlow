"""Unit tests for canonical digests, identifier/unit parsing, Pydantic contracts, and Revision Resolver."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from uuid import uuid4

import pytest
from pydantic import ValidationError

from docflow.core.canonical import (
    canonical_digest,
    extract_identifiers,
    parse_numeric_with_unit,
)
from docflow.domain.models import (
    ApplicabilityScope,
    DocumentFamily,
    DocumentRevision,
    IndexSnapshot,
    Principal,
    QueryScopeInput,
    RevisionStatusEvent,
)
from docflow.domain.resolver import RevisionApplicabilityResolver


def test_canonical_digest_key_order_and_decimal_invariance() -> None:
    d1 = canonical_digest({"b": Decimal("10.50"), "a": [1, 2]})
    d2 = canonical_digest({"a": [1, 2], "b": Decimal("10.5")})
    assert d1 == d2
    assert d1 != canonical_digest({"a": [1, 2], "b": Decimal("10.51")})


def test_exact_identifier_preserves_variant_suffixes() -> None:
    _, exact = extract_identifiers("Compare AX-200 with AX-200A, qc_710-std and M12x1.75 bolt.")
    assert "AX-200" in exact
    assert "AX-200A" in exact
    assert "QC-710-STD" in exact
    assert "M12X1.75" in exact
    assert len(set(exact)) == 4


def test_unit_normalization_is_decimal_and_deterministic() -> None:
    val, unit, c_val, c_unit = parse_numeric_with_unit("750 saat")
    assert val == Decimal("750") and unit == "saat"
    assert c_val == Decimal("750") and c_unit == "h"

    val2, unit2, c_val2, c_unit2 = parse_numeric_with_unit("1,5 cm")
    assert val2 == Decimal("1.5") and unit2 == "cm"
    assert c_val2 == Decimal("15") and c_unit2 == "mm"

    val3, unit3, c_val3, c_unit3 = parse_numeric_with_unit("12 bar")
    assert val3 == Decimal("12") and unit3 == "bar"
    assert c_val3 == Decimal("1200") and c_unit3 == "kPa"


def test_strict_contracts_forbid_extra_actor_or_invalid_dates() -> None:
    with pytest.raises(ValidationError):
        QueryScopeInput(product_code="AX-200", tenant_id="spoofed")  # type: ignore[call-arg]

    fid = uuid4()
    with pytest.raises(ValidationError):
        DocumentRevision(
            tenant_id="t1",
            family_id=fid,
            revision_label="R1",
            source_filename="a.pdf",
            source_sha256="a" * 64,
            page_count=1,
            valid_from=date(2026, 5, 1),
            valid_to=date(2026, 5, 1),  # Must be strictly > valid_from
            status="approved",
        )


def test_resolver_supersession_draft_exclusion_and_historical_as_of() -> None:
    principal = Principal(subject_id="u1", tenant_id="t1", roles=["engineer"])
    fam = DocumentFamily(tenant_id="t1", code="AX-200", title="Pump", document_type="manual", owner="eng")

    r1 = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R1",
        source_filename="r1.pdf",
        source_sha256="1" * 64,
        page_count=1,
        valid_from=date(2025, 1, 1),
        status="approved",
        applicability=ApplicabilityScope(product_codes=["AX-200"]),
        authority_rank=100,
    )
    r2 = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R2",
        source_filename="r2.pdf",
        source_sha256="2" * 64,
        page_count=1,
        valid_from=date(2026, 3, 1),
        status="approved",
        supersedes_revision_id=r1.revision_id,
        applicability=ApplicabilityScope(product_codes=["AX-200"]),
        authority_rank=100,
    )
    r3_draft = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R3",
        source_filename="r3.pdf",
        source_sha256="3" * 64,
        page_count=1,
        valid_from=date(2026, 6, 1),
        status="draft",
        supersedes_revision_id=r2.revision_id,
        applicability=ApplicabilityScope(product_codes=["AX-200"]),
        authority_rank=100,
    )

    run1, run2, run3 = uuid4(), uuid4(), uuid4()
    snap = IndexSnapshot(
        tenant_id="t1",
        revision_run_map={
            str(r1.revision_id): str(run1),
            str(r2.revision_id): str(run2),
            str(r3_draft.revision_id): str(run3),
        },
        manifest_digest="f" * 64,
        embedding_model_id="m1",
        embedding_model_revision="v1",
        sparse_analyzer_version="s1",
        chunker_config_hash="c" * 64,
        status="published",
    )
    events = {
        r1.revision_id: [
            RevisionStatusEvent(
                revision_id=r1.revision_id,
                status="approved",
                effective_at=datetime(2025, 1, 1, tzinfo=timezone.utc),
                actor_id="qa",
            )
        ],
        r2.revision_id: [
            RevisionStatusEvent(
                revision_id=r2.revision_id,
                status="approved",
                effective_at=datetime(2026, 3, 1, tzinfo=timezone.utc),
                actor_id="qa",
            )
        ],
        r3_draft.revision_id: [
            RevisionStatusEvent(
                revision_id=r3_draft.revision_id,
                status="draft",
                effective_at=datetime(2026, 6, 1, tzinfo=timezone.utc),
                actor_id="eng",
            )
        ],
    }

    resolver = RevisionApplicabilityResolver()
    fams = {fam.family_id: fam}
    revs = {r.revision_id: r for r in (r1, r2, r3_draft)}

    # Current on 2026-12-06 -> selects R2 only (R1 superseded, R3 draft)
    cur = resolver.resolve(
        principal=principal,
        snapshot=snap,
        families=fams,
        revisions=revs,
        status_events=events,
        mode="current",
        query_scope=QueryScopeInput(product_code="AX-200"),
        reference_date=date(2026, 12, 6),
    )
    assert [r.revision_label for r in cur.eligible_revisions] == ["R2"]

    # Historical as_of on 2025-07-01 -> selects R1 (R2 not yet valid)
    hist = resolver.resolve(
        principal=principal,
        snapshot=snap,
        families=fams,
        revisions=revs,
        status_events=events,
        mode="as_of",
        query_scope=QueryScopeInput(product_code="AX-200"),
        reference_date=date(2025, 7, 1),
    )
    assert [r.revision_label for r in hist.eligible_revisions] == ["R1"]

    # Historical as_of WITHOUT approval event evidence -> fails closed with conflict
    hist_no_ev = resolver.resolve(
        principal=principal,
        snapshot=snap,
        families=fams,
        revisions=revs,
        status_events={},
        mode="as_of",
        query_scope=QueryScopeInput(product_code="AX-200"),
        reference_date=date(2025, 7, 1),
    )
    assert hist_no_ev.status_override == "conflict"
    assert hist_no_ev.eligible_revisions == []


def test_resolver_fails_closed_on_unknown_authority_or_unknown_scope() -> None:
    principal = Principal(subject_id="u1", tenant_id="t1", roles=["reader"])
    fam = DocumentFamily(tenant_id="t1", code="SB-10", title="Bulletin", document_type="sb", owner="eng")
    ra = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="A",
        source_filename="a.pdf",
        source_sha256="a" * 64,
        page_count=1,
        valid_from=date(2026, 1, 1),
        status="approved",
        authority_rank=None,  # Unknown authority rank!
    )
    rb = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="B",
        source_filename="b.pdf",
        source_sha256="b" * 64,
        page_count=1,
        valid_from=date(2026, 1, 2),
        status="approved",
        authority_rank=100,
    )
    snap = IndexSnapshot(
        tenant_id="t1",
        revision_run_map={str(ra.revision_id): str(uuid4()), str(rb.revision_id): str(uuid4())},
        manifest_digest="e" * 64,
        embedding_model_id="m1",
        embedding_model_revision="v1",
        sparse_analyzer_version="s1",
        chunker_config_hash="c" * 64,
        status="published",
    )
    res = RevisionApplicabilityResolver().resolve(
        principal=principal,
        snapshot=snap,
        families={fam.family_id: fam},
        revisions={ra.revision_id: ra, rb.revision_id: rb},
        status_events={},
        mode="current",
        query_scope=QueryScopeInput(),
        reference_date=date(2026, 12, 6),
    )
    assert res.status_override == "conflict"
    assert res.eligible_revisions == []


def test_revision_label_cannot_be_filename() -> None:
    with pytest.raises(ValidationError):
        DocumentRevision(
            tenant_id="t1",
            family_id=uuid4(),
            revision_label="ax200_v2.pdf",
            source_filename="ax200_v2.pdf",
            source_sha256="a" * 64,
            page_count=1,
            valid_from=date(2026, 1, 1),
            status="approved",
        )


def test_transitive_supersession_across_intermediate_withdrawn_revision() -> None:
    """R0 (approved) <- R1 (withdrawn) <- R2 (approved): R0 must still be superseded by R2!"""
    principal = Principal(subject_id="u1", tenant_id="t1", roles=["engineer"])
    fam = DocumentFamily(tenant_id="t1", code="TR-100", title="Spec", document_type="manual", owner="eng")
    r0 = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R0",
        source_filename="r0.pdf",
        source_sha256="0" * 64,
        page_count=1,
        valid_from=date(2024, 1, 1),
        status="approved",
        authority_rank=100,
    )
    r1_withdrawn = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R1",
        source_filename="r1.pdf",
        source_sha256="1" * 64,
        page_count=1,
        valid_from=date(2025, 1, 1),
        status="withdrawn",
        supersedes_revision_id=r0.revision_id,
        authority_rank=100,
    )
    r2_active = DocumentRevision(
        tenant_id="t1",
        family_id=fam.family_id,
        revision_label="R2",
        source_filename="r2.pdf",
        source_sha256="2" * 64,
        page_count=1,
        valid_from=date(2026, 1, 1),
        status="approved",
        supersedes_revision_id=r1_withdrawn.revision_id,
        authority_rank=100,
    )
    snap = IndexSnapshot(
        tenant_id="t1",
        revision_run_map={
            str(r0.revision_id): str(uuid4()),
            str(r1_withdrawn.revision_id): str(uuid4()),
            str(r2_active.revision_id): str(uuid4()),
        },
        manifest_digest="d" * 64,
        embedding_model_id="m1",
        embedding_model_revision="v1",
        sparse_analyzer_version="s1",
        chunker_config_hash="c" * 64,
        status="published",
    )
    res = RevisionApplicabilityResolver().resolve(
        principal=principal,
        snapshot=snap,
        families={fam.family_id: fam},
        revisions={r.revision_id: r for r in (r0, r1_withdrawn, r2_active)},
        status_events={},
        mode="current",
        query_scope=QueryScopeInput(),
        reference_date=date(2026, 12, 6),
    )
    assert [r.revision_label for r in res.eligible_revisions] == ["R2"]
    assert res.rejected_reasons[str(r0.revision_id)] == "superseded_by_active_revision"

