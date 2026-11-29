"""Retrieval evaluation on the SYNTHETIC corpus.

Questions are generated from the database ground truth, so we know exactly which chunks are
relevant. These numbers are a DEVELOPMENT CHECK on synthetic data, not real-world performance.
"""
import re
import time
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.models import Document, DocumentChunk, Incident
from app.rag import keyword_index
from app.rag.hybrid_search import SearchFilters
from app.rag.query_processor import analyze_query
from app.rag.retriever import retrieve

CORPUS_NAME = re.compile(r"NW-\d{3}_report\.pdf")
INCIDENT_PHRASES = {
    "Lost Circulation": "lost circulation",
    "Stuck Pipe": "stuck pipe",
    "Differential Sticking": "differential sticking",
    "Wellbore Instability": "wellbore instability",
    "Kick": "kick",
    "Mud Loss": "mud loss",
    "Equipment Failure": "equipment failure",
}
# name, retrieval mode, use query analysis (filters, boosts, synonyms)?
CONFIGS = [
    ("vector_only", "vector", False),
    ("keyword_only", "bm25", False),
    ("hybrid", "hybrid", False),
    ("hybrid_with_query_analysis", "hybrid", True),
]
NOTE = ("Questions are generated from SYNTHETIC ground truth. These numbers are a development check, "
        "not real-world performance.")


@dataclass
class EvalQuestion:
    kind: str
    text: str
    relevant: frozenset


def precision_at_k(retrieved: list[int], relevant, k: int) -> float:
    return sum(1 for c in retrieved[:k] if c in relevant) / k if k else 0.0


def recall_at_k(retrieved: list[int], relevant, k: int) -> float:
    return sum(1 for c in retrieved[:k] if c in relevant) / len(relevant) if relevant else 0.0


def hit_at_k(retrieved: list[int], relevant, k: int) -> float:
    return 1.0 if any(c in relevant for c in retrieved[:k]) else 0.0


def reciprocal_rank(retrieved: list[int], relevant) -> float:
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def corpus_document_ids(db: Session) -> list[int]:
    """The original synthetic text PDFs (copies in other formats are left out so they cannot distort the metrics)."""
    documents = db.scalars(
        select(Document).where(Document.status == "indexed", Document.is_synthetic.is_(True))).all()
    return [d.id for d in documents if CORPUS_NAME.fullmatch(d.original_filename)]


def build_eval_questions(db: Session, corpus_ids: list[int], max_per_kind: int = 25) -> list[EvalQuestion]:
    page3 = db.scalars(select(DocumentChunk).where(
        DocumentChunk.document_id.in_(corpus_ids), DocumentChunk.page_number == 3)).all()
    by_key = {(c.well_code, c.depth_start): c for c in page3}
    incidents = db.scalars(
        select(Incident).where(Incident.is_synthetic.is_(True))
        .options(selectinload(Incident.well), selectinload(Incident.formation)).order_by(Incident.id)).all()

    entries = []  # (incident, the chunk that describes it)
    for incident in incidents:
        chunk = by_key.get((incident.well.well_code, incident.depth_start))
        if chunk is not None:
            entries.append((incident, chunk))

    questions: list[EvalQuestion] = []

    groups: dict = {}   # 1. one well, one incident type
    for incident, chunk in entries:
        if incident.incident_type in INCIDENT_PHRASES:
            groups.setdefault((incident.well.well_code, incident.incident_type), set()).add(chunk.id)
    for (well_code, incident_type), ids in list(groups.items())[:max_per_kind]:
        text = f"Describe the {INCIDENT_PHRASES[incident_type]} incident in {well_code}."
        questions.append(EvalQuestion("well_incident", text, frozenset(ids)))

    groups = {}         # 2. an incident type in a formation, across wells
    for incident, chunk in entries:
        if incident.incident_type in INCIDENT_PHRASES and incident.formation is not None:
            groups.setdefault((incident.incident_type, incident.formation.name), set()).add(chunk.id)
    for (incident_type, formation), ids in list(groups.items())[:max_per_kind]:
        text = f"Which wells had {INCIDENT_PHRASES[incident_type]} in the {formation}?"
        questions.append(EvalQuestion("type_in_formation", text, frozenset(ids)))

    windows = sorted({int(incident.depth_start // 200) * 200 for incident, _ in entries})[:max_per_kind]
    for low in windows:   # 3. incidents inside a 200 m depth window
        high = low + 200
        ids = {chunk.id for incident, chunk in entries
               if incident.depth_start <= high
               and (incident.depth_end if incident.depth_end is not None else incident.depth_start) >= low}
        if ids:
            text = f"What incidents were reported between {low} and {high} metres?"
            questions.append(EvalQuestion("depth_interval", text, frozenset(ids)))
    return questions


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 3) if values else 0.0


def _summarise(rows: list[dict]) -> dict:
    return {
        "questions": len(rows),
        "hit_at_k": _mean([r["hit"] for r in rows]),
        "precision_at_k": _mean([r["precision"] for r in rows]),
        "recall_at_k": _mean([r["recall"] for r in rows]),
        "mrr": _mean([r["rr"] for r in rows]),
        "avg_latency_ms": round(_mean([r["ms"] for r in rows]), 1),
    }


def evaluate(db: Session, questions: list[EvalQuestion], corpus_ids: list[int], k: int = 5) -> dict:
    index = keyword_index.get_index(db)
    report = {"k": k, "corpus_documents": len(corpus_ids), "note": NOTE, "configs": {}}
    for name, mode, use_analysis in CONFIGS:
        rows = []
        for question in questions:
            filters = SearchFilters(document_ids=list(corpus_ids))  # always restrict to the evaluation corpus
            bm25_text = None
            if use_analysis:
                analysis = analyze_query(question.text, index)
                filters.well_codes = analysis.well_codes
                filters.depth_range = analysis.depth_range
                filters.prefer_incident_types = analysis.incident_types
                filters.prefer_formation_terms = analysis.formation_terms
                bm25_text = analysis.bm25_text
            started = time.perf_counter()
            found = retrieve(db, question.text, top_k=k, min_score=0.0, mode=mode,
                             filters=filters, bm25_text=bm25_text)
            elapsed_ms = (time.perf_counter() - started) * 1000
            ids = [item.chunk.id for item in found]
            rows.append({
                "kind": question.kind, "ms": elapsed_ms,
                "hit": hit_at_k(ids, question.relevant, k),
                "precision": precision_at_k(ids, question.relevant, k),
                "recall": recall_at_k(ids, question.relevant, k),
                "rr": reciprocal_rank(ids, question.relevant),
            })
        kinds = sorted({r["kind"] for r in rows})
        report["configs"][name] = {
            "overall": _summarise(rows),
            "by_kind": {kind: _summarise([r for r in rows if r["kind"] == kind]) for kind in kinds},
        }
    return report