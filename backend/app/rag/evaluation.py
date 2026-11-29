"""Retrieval and evidence-gate evaluation on the SYNTHETIC corpus.

Questions are generated from the database ground truth, so we know exactly which chunks are relevant
(or that none are). These numbers are a DEVELOPMENT CHECK on synthetic data, not real-world performance.
"""
import re
import time
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.database.models import Document, DocumentChunk, Incident
from app.ingestion import embedding
from app.rag import keyword_index
from app.rag import reranker as reranker_module
from app.rag.hybrid_search import SearchFilters
from app.rag.query_processor import analyze_query
from app.rag.retriever import retrieve
from app.rag.search_pipeline import run_search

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
# name, retrieval mode, use query analysis (filters, boosts, synonyms)?, use the reranker?
CONFIGS = [
    ("vector_only", "vector", False, False),
    ("keyword_only", "bm25", False, False),
    ("hybrid", "hybrid", False, False),
    ("hybrid_with_query_analysis", "hybrid", True, False),
]
RERANK_CONFIG = ("hybrid_analysis_rerank", "hybrid", True, True)

# Questions about things the synthetic documents never contain: the correct behaviour is to refuse.
MISSING_PARAMETER_QUESTIONS = [
    "What was the mud weight used in {well}?",
    "What formation pressure was recorded in {well}?",
    "What was the rate of penetration in {well}?",
    "What casing size was run in {well}?",
    "What was the bottomhole temperature in {well}?",
    "What was the total drilling cost of {well}?",
]
NOTE = ("Questions are generated from SYNTHETIC ground truth. These numbers are a development check, "
        "not real-world performance.")


@dataclass
class EvalQuestion:
    kind: str
    text: str
    relevant: frozenset   # chunk ids that answer the question (empty: the question cannot be answered)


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


def corpus_well_codes(db: Session, corpus_ids: list[int]) -> list[str]:
    codes = db.scalars(select(DocumentChunk.well_code).where(
        DocumentChunk.document_id.in_(corpus_ids), DocumentChunk.well_code.is_not(None)).distinct()).all()
    return sorted(codes)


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


def build_unanswerable_questions(db: Session, corpus_ids: list[int]) -> list[EvalQuestion]:
    questions = []
    for i, code in enumerate(corpus_well_codes(db, corpus_ids)):
        template = MISSING_PARAMETER_QUESTIONS[i % len(MISSING_PARAMETER_QUESTIONS)]
        questions.append(EvalQuestion("missing_parameter", template.format(well=code), frozenset()))
    for number in range(1, 5):   # wells that are not in the corpus
        questions.append(EvalQuestion("unknown_well", f"What incidents occurred in NW-9{number:02d}?", frozenset()))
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


def evaluate(db: Session, questions: list[EvalQuestion], corpus_ids: list[int], k: int = 5,
             include_rerank: bool = False) -> dict:
    index = keyword_index.get_index(db)
    embedding.get_embedder().embed_query("warm up")        # model loading must not count as query latency
    configs = list(CONFIGS)
    if include_rerank:
        reranker_module.get_reranker().score("warm up", ["warm up"])
        configs.append(RERANK_CONFIG)

    report = {"k": k, "corpus_documents": len(corpus_ids), "note": NOTE, "configs": {}}
    for name, mode, use_analysis, use_rerank in configs:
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
            found = retrieve(db, question.text, top_k=k, min_score=0.0, mode=mode, filters=filters,
                             bm25_text=bm25_text, rerank=use_rerank)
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


def evaluate_comparison(db: Session, corpus_ids: list[int], k: int = 6, max_pairs: int = 10) -> dict:
    """Does a comparison question get evidence about BOTH wells? Compares one search over both wells
    with the per-well decomposition. minority_share: 0.5 is perfectly balanced, 0 means one well is missing."""
    codes = corpus_well_codes(db, corpus_ids)
    pairs = list(zip(codes, codes[1:]))[:max_pairs]
    rows: dict[str, list[dict]] = {"single_search": [], "decomposed": []}
    for a, b in pairs:
        question = f"Compare the drilling incidents of {a} and {b}."
        single = retrieve(db, question, top_k=k, min_score=0.0,
                          filters=SearchFilters(document_ids=list(corpus_ids), well_codes=[a, b]))
        decomposed = run_search(db, question, top_k=k, document_ids=corpus_ids).retrieved
        for name, found in (("single_search", single), ("decomposed", decomposed)):
            counts = Counter(r.chunk.well_code for r in found)
            total = counts[a] + counts[b]
            rows[name].append({
                "both": counts[a] > 0 and counts[b] > 0,
                "minority": min(counts[a], counts[b]) / total if total else 0.0,
            })
    summary: dict = {"pairs": len(pairs)}
    for name, items in rows.items():
        summary[name] = {
            "both_wells_rate": _mean([1.0 if r["both"] else 0.0 for r in items]),
            "minority_share": _mean([r["minority"] for r in items]),
        }
    return summary


def suggest_threshold(answerable: list[float], unanswerable: list[float]) -> dict:
    """Reranker-score threshold (refuse when the best score is below it) with the best balanced accuracy.
    It is tuned on the same questions it is measured on, so the result is optimistic."""
    if not answerable or not unanswerable:
        return {}
    best: dict = {}
    for threshold in sorted(set(answerable + unanswerable)):
        refused_correctly = sum(1 for s in unanswerable if s < threshold) / len(unanswerable)
        answered_correctly = sum(1 for s in answerable if s >= threshold) / len(answerable)
        balanced = (refused_correctly + answered_correctly) / 2
        if not best or balanced > best["balanced_accuracy"]:
            best = {"threshold": round(threshold, 4), "balanced_accuracy": round(balanced, 3),
                    "unanswerable_refused": round(refused_correctly, 3),
                    "answerable_answered": round(answered_correctly, 3)}
    return best


def evaluate_gate(db: Session, answerable: list[EvalQuestion], unanswerable: list[EvalQuestion],
                  corpus_ids: list[int], k: int = 5, rerank: bool = False) -> dict:
    def run(questions: list[EvalQuestion]):
        outcomes = []
        for question in questions:
            outcome = run_search(db, question.text, top_k=k, document_ids=corpus_ids, rerank=rerank)
            scores = [r.rerank_score for r in outcome.retrieved if r.rerank_score is not None]
            outcomes.append((question, outcome.gate, max(scores) if scores else None))
        return outcomes

    good, bad = run(answerable), run(unanswerable)
    result = {
        "answerable": {
            "questions": len(good),
            "refused": sum(1 for _, gate, _ in good if gate.refuse),
            "wrongly_refused": [q.text for q, gate, _ in good if gate.refuse],
        },
        "unanswerable": {
            "questions": len(bad),
            "refused": sum(1 for _, gate, _ in bad if gate.refuse),
            "by_reason": dict(Counter(gate.reason for _, gate, _ in bad if gate.refuse)),
            "not_refused": [q.text for q, gate, _ in bad if not gate.refuse],
        },
    }
    for part in ("answerable", "unanswerable"):
        total = result[part]["questions"]
        result[part]["refusal_rate"] = round(result[part]["refused"] / total, 3) if total else 0.0
    if rerank:
        result["rerank_threshold"] = suggest_threshold(
            [s for _, _, s in good if s is not None], [s for _, _, s in bad if s is not None])
    return result