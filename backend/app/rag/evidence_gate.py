"""Decide BEFORE calling the LLM whether the evidence can support an answer.

A small model cannot be trusted to refuse by itself, so the obvious cases are refused here,
deterministically and with a stated reason.
"""
from dataclasses import dataclass, field
from typing import Optional

from app.config import settings
from app.rag import domain
from app.rag.retriever import RetrievedChunk


@dataclass
class GateDecision:
    refuse: bool = False
    reason: Optional[str] = None    # no_evidence, parameter_missing, low_relevance
    detail: Optional[str] = None
    notes: list[str] = field(default_factory=list)


def decide(question: str, retrieved: list[RetrievedChunk]) -> GateDecision:
    if not retrieved:
        return GateDecision(True, "no_evidence", "No indexed passage matched the question and its filters.")

    notes: list[str] = []
    requested = domain.requested_parameters(question)
    if requested:
        present, missing = domain.parameters_supported(requested, [r.chunk.content for r in retrieved])
        if not present:
            return GateDecision(True, "parameter_missing", ", ".join(missing))
        if missing:
            notes.append("The retrieved evidence does not mention: " + ", ".join(missing)
                         + ". Do not state values for these.")

    scores = [r.rerank_score for r in retrieved if r.rerank_score is not None]
    threshold = settings.rerank_min_score
    if threshold is not None and scores and max(scores) < threshold:
        return GateDecision(True, "low_relevance", f"best rerank score {max(scores):.2f} is below {threshold}")
    return GateDecision(False, notes=notes)