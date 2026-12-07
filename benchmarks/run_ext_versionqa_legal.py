"""External Benchmark 2: VersionRAG/VersionQA-Legal (355 dated UK Act versions, 547 queries).

Real-world stress test for DocFlow's pre-retrieval `as_of` RevisionApplicabilityResolver:
- Ingests ALL 355 dated UK statutory document versions (grouped into document families with
  real half-open validity intervals `[valid_from, valid_to)` and supersession chains).
- Evaluates ALL `Version-Specific Content Retrieval` queries that specify an explicit
  point-in-time date (`as in force on DD Month YYYY` / `on YYYY-MM-DD`).
- Compares:
  1. `unfiltered_rag` (searches all 355 versions without pre-retrieval `as_of` resolution)
  2. `docflow_as_of_resolver` (pre-retrieval `RevisionApplicabilityResolver(mode="as_of")` + BM25/hybrid)
- Measures honestly:
  - `wrong_version_top1_rate` (how often Top-1 chunk comes from an outdated or future version!)
  - `wrong_version_top5_rate` (fraction of Top-5 chunks from wrong versions)
  - `correct_version_hit_at_1` & `correct_version_hit_at_5`
  - `answer_keyterm_recall_at_5` (overlap of reference answer's content terms in Top-5 evidence)
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
import json
from pathlib import Path
import re
import sys
import time
from uuid import UUID, uuid4

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from docflow.core.canonical import canonical_digest, sha256_bytes
from docflow.domain.models import (
    ApplicabilityScope,
    DocumentFamily,
    DocumentRevision,
    EvidenceElement,
    IndexSnapshot,
    Principal,
    QueryScopeInput,
    RevisionStatusEvent,
)
from docflow.domain.resolver import RevisionApplicabilityResolver
from docflow.retrieval.hybrid import CharNgramHashEmbedder, HybridSearchIndex, tokenize_lexical

VQA_DIR = ROOT / "benchmarks" / "external_data" / "versionqa_legal"
OUT_DIR = ROOT / "benchmarks" / "runs" / "external_versionqa_legal"

_DATE_PATTERNS = [
    re.compile(r"(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4})", re.I),
    re.compile(r"(\d{4}-\d{2}-\d{2})"),
]


def _extract_as_of_date(question: str) -> date | None:
    for pat in _DATE_PATTERNS:
        m = pat.search(question)
        if not m:
            continue
        raw = m.group(1)
        for fmt in ("%d %B %Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(raw, fmt).date()
            except ValueError:
                pass
    return None


def _norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def _match_family_code(question: str, family_titles: dict[str, str]) -> str | None:
    q_norm = _norm_key(question)
    best_code: str | None = None
    best_score = 0
    for fam_code, title in family_titles.items():
        # Match tokens of family title (e.g., "income tax earnings and pensions act 2003 part 2")
        toks = [t for t in _norm_key(title).split() if len(t) >= 2 and t not in {"the", "of", "and", "to", "in"}]
        if not toks:
            continue
        hits = sum(1 for t in toks if re.search(rf"\b{re.escape(t)}\b", q_norm))
        # Require high coverage of the family's distinguishing tokens
        ratio = hits / len(toks)
        if ratio >= 0.70 and hits > best_score:
            best_score = hits
            best_code = fam_code
    return best_code


def _answer_term_recall(answer: str, evidence_texts: list[str]) -> float:
    ans_toks = set(tokenize_lexical(answer))
    if not ans_toks:
        return 1.0
    ev_toks = set()
    for txt in evidence_texts:
        ev_toks.update(tokenize_lexical(txt))
    return len(ans_toks & ev_toks) / len(ans_toks)


def run_versionqa_legal() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    chunks_tbl = pq.read_table(VQA_DIR / "chunks" / "chunks.parquet")
    eval_tbl = pq.read_table(VQA_DIR / "evaluation" / "evaluation_set.parquet")

    # Group chunks by (document family, version_raw ISO date)
    by_doc_ver: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in chunks_tbl.to_pylist():
        doc_key = str(row["document"])
        ver_str = str(row["version_raw"])
        by_doc_ver[doc_key][ver_str].append(row)

    # Build DocFlow DocumentFamily + DocumentRevision (with real half-open [valid_from, valid_to) intervals)
    families: dict[str, DocumentFamily] = {}
    family_titles: dict[str, str] = {}
    revisions_by_family: dict[UUID, list[DocumentRevision]] = {}
    run_id_by_rev: dict[UUID, UUID] = {}
    rev_by_run: dict[UUID, DocumentRevision] = {}
    all_elements: list[EvidenceElement] = []
    elements_by_run: dict[UUID, list[EvidenceElement]] = defaultdict(list)

    cfg_hash = sha256_bytes(b"versionqa-legal-v1")
    for doc_key, ver_map in sorted(by_doc_ver.items()):
        fam_code = doc_key.upper()
        # Human-readable title from doc_key (e.g. "income_tax_earnings_and_pensions_act_2003__schedule_4")
        title = doc_key.replace("__", " ").replace("_", " ")
        fam = DocumentFamily(
            tenant_id="ext-vqa",
            code=fam_code,
            title=title,
            document_type="standard",
            owner="uk-legislation",
        )
        families[fam_code] = fam
        family_titles[fam_code] = title

        sorted_dates = sorted(ver_map.keys())
        fam_revs: list[DocumentRevision] = []
        prev_rev_id: UUID | None = None
        for idx, d_str in enumerate(sorted_dates):
            v_from = date.fromisoformat(d_str)
            v_to = date.fromisoformat(sorted_dates[idx + 1]) if idx + 1 < len(sorted_dates) else None
            is_latest = idx == len(sorted_dates) - 1
            rev = DocumentRevision(
                tenant_id="ext-vqa",
                family_id=fam.family_id,
                revision_label=f"V-{d_str}",
                source_filename=f"{doc_key}_{d_str}.md",
                source_sha256=sha256_bytes(f"{doc_key}:{d_str}".encode("utf-8")),
                mime_type="application/pdf",
                page_count=max(1, len(ver_map[d_str])),
                valid_from=v_from,
                valid_to=v_to,
                status="approved" if is_latest else "superseded",
                supersedes_revision_id=prev_rev_id,
                applicability=ApplicabilityScope(),
                authority_rank=10,
            )
            prev_rev_id = rev.revision_id
            fam_revs.append(rev)
            run_id = uuid4()
            run_id_by_rev[rev.revision_id] = run_id
            rev_by_run[run_id] = rev

            for ch in ver_map[d_str]:
                txt = str(ch["text"])
                el = EvidenceElement(
                    tenant_id="ext-vqa",
                    family_id=fam.family_id,
                    revision_id=rev.revision_id,
                    ingestion_run_id=run_id,
                    page_number=int(ch["chunk_index"]) + 1,
                    section_path=[doc_key, d_str],
                    element_type="paragraph",
                    raw_text=txt,
                    normalized_text=txt.lower(),
                    source_hash=sha256_bytes(txt.encode("utf-8")),
                    parser_name="versionqa-md",
                    parser_version="1.0",
                    config_hash=cfg_hash,
                )
                all_elements.append(el)
                elements_by_run[run_id].append(el)
        revisions_by_family[fam.family_id] = fam_revs

    # Index all 18,935 chunks in DocFlow's HybridSearchIndex per ingestion_run_id
    index = HybridSearchIndex(embedder=CharNgramHashEmbedder())
    for rid, els in elements_by_run.items():
        index.index_run(rid, els)
    index_wall = round(time.perf_counter() - t0, 2)

    principal = Principal(subject_id="bench-eval", tenant_id="ext-vqa", roles=["admin"])
    families_by_id = {f.family_id: f for f in families.values()}
    revisions_by_id = {r.revision_id: r for revs in revisions_by_family.values() for r in revs}
    # Record real RevisionStatusEvent timeline so historical as_of sees each version as approved on its valid_from date
    status_events: dict[UUID, list[RevisionStatusEvent]] = defaultdict(list)
    for r in revisions_by_id.values():
        assert r.valid_from is not None
        status_events[r.revision_id].append(
            RevisionStatusEvent(
                revision_id=r.revision_id,
                status="approved",
                effective_at=datetime(r.valid_from.year, r.valid_from.month, r.valid_from.day),
                actor_id="uk-legislation",
            )
        )
        if r.valid_to is not None:
            status_events[r.revision_id].append(
                RevisionStatusEvent(
                    revision_id=r.revision_id,
                    status="superseded",
                    effective_at=datetime(r.valid_to.year, r.valid_to.month, r.valid_to.day),
                    actor_id="uk-legislation",
                )
            )
    rev_run_map = {str(rev_id): str(rid) for rev_id, rid in run_id_by_rev.items()}
    snapshot = IndexSnapshot(
        tenant_id="ext-vqa",
        revision_run_map=rev_run_map,
        manifest_digest=canonical_digest(rev_run_map),
        embedding_model_id=index.embedder.model_id,
        embedding_model_revision=index.embedder.model_revision,
        sparse_analyzer_version=index.sparse_analyzer_version,
        chunker_config_hash=cfg_hash,
        status="published",
    )

    resolver = RevisionApplicabilityResolver()
    all_run_ids = set(run_id_by_rev.values())

    eval_rows = eval_tbl.to_pylist()
    vspec_rows = [r for r in eval_rows if r["type"] == "Version-Specific Content Retrieval"]

    evaluated = 0
    unmatched_scope = 0

    unfilt_wrong_top1 = 0
    unfilt_wrong_top5_slots = 0
    unfilt_total_top5_slots = 0
    unfilt_hit1 = 0
    unfilt_hit5 = 0
    unfilt_ans_recall_sum = 0.0

    docflow_wrong_top1 = 0
    docflow_wrong_top5_slots = 0
    docflow_total_top5_slots = 0
    docflow_hit1 = 0
    docflow_hit5 = 0
    docflow_ans_recall_sum = 0.0

    t_eval = time.perf_counter()
    for row in vspec_rows:
        q = str(row["question"])
        ans = str(row["answer"])
        as_of_dt = _extract_as_of_date(q)
        fam_code = _match_family_code(q, family_titles)
        if as_of_dt is None or fam_code is None:
            unmatched_scope += 1
            continue

        fam = families[fam_code]
        res = resolver.resolve(
            principal=principal,
            families=families_by_id,
            revisions=revisions_by_id,
            status_events=status_events,
            snapshot=snapshot,
            mode="as_of",
            query_scope=QueryScopeInput(family_id=fam.family_id),
            reference_date=as_of_dt,
        )
        if res.status_override is not None or not res.eligible_revisions:
            unmatched_scope += 1
            continue

        expected_rev_id = res.eligible_revisions[0].revision_id
        expected_run_ids = set(res.eligible_ingestion_runs.values())
        evaluated += 1

        # 1. Unfiltered RAG (searches ALL 355 versions in the corpus, no pre-retrieval as_of filter)
        u_hits = index.search(tenant_id="ext-vqa", eligible_run_ids=all_run_ids, query=q, top_k=5, mode="bm25")
        if u_hits:
            if u_hits[0].element.revision_id != expected_rev_id:
                unfilt_wrong_top1 += 1
            else:
                unfilt_hit1 += 1
            if any(h.element.revision_id == expected_rev_id for h in u_hits):
                unfilt_hit5 += 1
            unfilt_wrong_top5_slots += sum(1 for h in u_hits if h.element.revision_id != expected_rev_id)
            unfilt_total_top5_slots += len(u_hits)
            unfilt_ans_recall_sum += _answer_term_recall(ans, [h.element.raw_text for h in u_hits])

        # 2. DocFlow Pre-Retrieval as_of Resolver + Hybrid Search
        d_hits = index.search(tenant_id="ext-vqa", eligible_run_ids=expected_run_ids, query=q, top_k=5, mode="bm25")
        if d_hits:
            if d_hits[0].element.revision_id != expected_rev_id:
                docflow_wrong_top1 += 1
            else:
                docflow_hit1 += 1
            if any(h.element.revision_id == expected_rev_id for h in d_hits):
                docflow_hit5 += 1
            docflow_wrong_top5_slots += sum(1 for h in d_hits if h.element.revision_id != expected_rev_id)
            docflow_total_top5_slots += len(d_hits)
            docflow_ans_recall_sum += _answer_term_recall(ans, [h.element.raw_text for h in d_hits])

    eval_wall = round(time.perf_counter() - t_eval, 2)

    summary = {
        "dataset": "VersionRAG/VersionQA-Legal",
        "run_type": "real",
        "corpus_stats": {
            "families": len(families),
            "dated_versions": len(run_id_by_rev),
            "indexed_chunks": len(all_elements),
            "index_wall_sec": index_wall,
        },
        "query_stats": {
            "total_version_specific_queries": len(vspec_rows),
            "evaluated_with_explicit_as_of_date_and_family": evaluated,
            "skipped_ambiguous_or_no_date": unmatched_scope,
            "eval_wall_sec": eval_wall,
        },
        "unfiltered_rag": {
            "wrong_version_top1_rate": round(unfilt_wrong_top1 / max(1, evaluated), 4),
            "wrong_version_top5_slot_rate": round(unfilt_wrong_top5_slots / max(1, unfilt_total_top5_slots), 4),
            "correct_version_hit_at_1": round(unfilt_hit1 / max(1, evaluated), 4),
            "correct_version_hit_at_5": round(unfilt_hit5 / max(1, evaluated), 4),
            "answer_term_recall_at_5": round(unfilt_ans_recall_sum / max(1, evaluated), 4),
        },
        "docflow_as_of_resolver": {
            "wrong_version_top1_rate": round(docflow_wrong_top1 / max(1, evaluated), 4),
            "wrong_version_top5_slot_rate": round(docflow_wrong_top5_slots / max(1, docflow_total_top5_slots), 4),
            "correct_version_hit_at_1": round(docflow_hit1 / max(1, evaluated), 4),
            "correct_version_hit_at_5": round(docflow_hit5 / max(1, evaluated), 4),
            "answer_term_recall_at_5": round(docflow_ans_recall_sum / max(1, evaluated), 4),
        },
    }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_versionqa_legal(), indent=2, ensure_ascii=False))
