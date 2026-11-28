"""Simple RAG: retrieve, build context, generate, validate, save."""
import time
from typing import Optional

from sqlalchemy.orm import Session

from app.database.models import QueryHistory
from app.rag import citations, generator
from app.rag.context_builder import build_context
from app.rag.prompt_templates import (
    DISCLAIMER, INSUFFICIENT_MESSAGE, INSUFFICIENT_TOKEN, SYSTEM_PROMPT, build_user_prompt,
)
from app.rag.response_validator import validate_answer
from app.rag.retriever import retrieve


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def retrieve_sources(db: Session, question: str, *, top_k=None, well_code=None, incident_type=None) -> tuple[list[dict], float]:
    """Evidence only, no LLM. Useful for debugging retrieval."""
    step = time.perf_counter()
    retrieved = retrieve(db, question, top_k=top_k, well_code=well_code, incident_type=incident_type)
    sources = citations.build_sources(build_context(retrieved).used) if retrieved else []
    return sources, _ms(step)


def answer_question(
    db: Session, question: str, *, top_k: Optional[int] = None, well_code: Optional[str] = None,
    incident_type: Optional[str] = None, user_id: Optional[int] = None,
) -> dict:
    total_start = time.perf_counter()
    filters = {k: v for k, v in {"well_code": well_code, "incident_type": incident_type}.items() if v}

    step = time.perf_counter()
    retrieved = retrieve(db, question, top_k=top_k, well_code=well_code, incident_type=incident_type)
    retrieval_ms = _ms(step)

    sources: list[dict] = []
    warnings: list[str] = []
    generation_ms = 0.0
    model_name = None

    if not retrieved:
        # Nothing relevant enough: do not even ask the LLM.
        answer, answer_type = INSUFFICIENT_MESSAGE, "insufficient_evidence"
    else:
        context = build_context(retrieved)
        sources = citations.build_sources(context.used)
        step = time.perf_counter()
        generation = generator.generate(SYSTEM_PROMPT, build_user_prompt(context.text, question))
        generation_ms = _ms(step)
        model_name = generation.model

        if generation.text.strip().upper().startswith(INSUFFICIENT_TOKEN):
            answer, answer_type = INSUFFICIENT_MESSAGE, "insufficient_evidence"
        else:
            result = validate_answer(generation.text, len(sources), context.text)
            answer, answer_type, warnings = result.answer, "generated", result.warnings
            for source in sources:
                source["cited"] = source["number"] in result.cited

    total_ms = _ms(total_start)
    history = QueryHistory(
        user_id=user_id, question=question, query_type="simple_rag", answer=answer,
        sources=sources, filters=filters or None, model_name=model_name, latency_ms=total_ms,
    )
    db.add(history)
    db.commit()
    db.refresh(history)

    return {
        "query_id": history.id,
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "sources": sources,
        "warnings": warnings,
        "contains_synthetic_data": any(s["is_synthetic"] for s in sources),
        "disclaimer": DISCLAIMER,
        "model": model_name,
        "latency": {"retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "total_ms": total_ms},
    }