"""Turn a question into a small search plan and run it.

Rule-based on purpose (transparent, free, fast). The plan is shown to the user so they can see how the
question was understood. A comparison of several wells NAMED in the question is searched one well at a time,
so that every well is represented in the evidence instead of one well filling all the slots.
(A set of wells found by a nearby search is searched as ONE group: that is not a comparison.)
"""
from dataclasses import dataclass, field, replace
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.rag.hybrid_search import SearchFilters
from app.rag.query_processor import QueryAnalysis
from app.rag.retriever import RetrievedChunk, retrieve

MAX_COMPARED_WELLS = 4


@dataclass
class SubQuery:
    label: str
    filters: SearchFilters
    top_k: int


@dataclass
class Plan:
    steps: list[str] = field(default_factory=list)
    subqueries: list[SubQuery] = field(default_factory=list)
    balanced: bool = False   # True: results of the sub-queries are interleaved


def _describe_wells(codes: list[str]) -> str:
    if len(codes) <= 6:
        return ", ".join(codes)
    return f"{len(codes)} wells ({', '.join(codes[:6])}, ...)"


def build_plan(analysis: QueryAnalysis, filters: SearchFilters, top_k: int, mode: Optional[str] = None) -> Plan:
    steps: list[str] = []
    wells = filters.well_codes
    if wells:
        steps.append(f"Restrict the search to well(s): {_describe_wells(wells)}.")
    if filters.depth_range:
        low, high = filters.depth_range
        where = f"at {low:g} m" if low == high else f"{low:g}-{high:g} m"
        steps.append(f"Keep only passages whose depth interval overlaps {where}.")
    if filters.incident_type:
        steps.append(f"Keep only passages classified as {filters.incident_type}.")
    if filters.prefer_incident_types:
        steps.append("Rank passages about " + ", ".join(filters.prefer_incident_types) + " higher.")
    if filters.prefer_formation_terms:
        steps.append("Rank passages mentioning " + ", ".join(filters.prefer_formation_terms) + " higher.")

    named = [code for code in analysis.well_codes if code in wells]
    if len(named) >= 2:
        chosen = named[:MAX_COMPARED_WELLS]
        per_well = max(2, top_k // len(chosen))
        if len(named) > MAX_COMPARED_WELLS:
            steps.append(f"Only the first {MAX_COMPARED_WELLS} wells are compared.")
        steps.append(f"Search each well separately ({per_well} passages each) so that every well is represented.")
        subqueries = [SubQuery(f"well {code}", replace(filters, well_codes=[code]), per_well) for code in chosen]
        return Plan(steps, subqueries, balanced=True)

    steps.append(f"Search the indexed passages ({mode or settings.rag_retrieval_mode} search) and keep the best {top_k}.")
    return Plan(steps, [SubQuery("all documents", filters, top_k)], balanced=False)


def run_plan(db: Session, plan: Plan, question: str, bm25_text: Optional[str], *,
             mode: Optional[str] = None, rerank: Optional[bool] = None) -> tuple[list[RetrievedChunk], list[str]]:
    """Returns (retrieved chunks, notes)."""
    per_subquery: list[list[RetrievedChunk]] = []
    notes: list[str] = []
    for sub in plan.subqueries:
        found = retrieve(db, question, top_k=sub.top_k, filters=sub.filters,
                         bm25_text=bm25_text, mode=mode, rerank=rerank)
        if not found and plan.balanced:
            notes.append(f"No evidence was found for {sub.label}.")
        per_subquery.append(found)

    if not plan.balanced:
        return (per_subquery[0] if per_subquery else []), notes

    merged: list[RetrievedChunk] = []   # round robin: best of each well first
    for rank in range(max((len(found) for found in per_subquery), default=0)):
        for found in per_subquery:
            if rank < len(found):
                merged.append(found[rank])
    return merged, notes