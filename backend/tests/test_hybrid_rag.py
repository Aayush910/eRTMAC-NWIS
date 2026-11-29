import pytest
from sqlalchemy import select

from app.core.exceptions import LLMUnavailableError  # noqa: F401  (kept for readability of the imports below)
from app.database.models import Incident
from app.rag import generator
from app.rag.evaluation import (
    build_eval_questions, corpus_document_ids, evaluate, hit_at_k, precision_at_k,
    recall_at_k, reciprocal_rank,
)
from app.rag.generator import Generation
from app.rag.hybrid_search import SearchFilters
from app.rag.prompt_templates import INSUFFICIENT_MESSAGE
from app.rag.response_validator import is_refusal
from app.rag.retriever import retrieve
from app.services import chat_service


def use_fake_llm(monkeypatch, text):
    def fake(system_prompt, user_prompt, client=None):
        return Generation(text=text, model="fake-llm", latency_ms=1.0)
    monkeypatch.setattr(generator, "generate", fake)


def lost_circulation_well(db) -> str:
    return db.scalars(select(Incident).where(Incident.incident_type == "Lost Circulation")).first().well.well_code


# ---------- refusal detection (the bug found with the real model) ----------
@pytest.mark.parametrize("text", ["[1] [2] INSUFFICIENT_EVIDENCE", "INSUFFICIENT_EVIDENCE.", "insufficient_evidence"])
def test_refusals_are_recognised(text):
    assert is_refusal(text)


def test_a_real_answer_that_mentions_the_token_is_not_a_refusal():
    assert not is_refusal("Losses occurred at 700 m MD in NW-001 [1]. INSUFFICIENT_EVIDENCE for the other wells.")


def test_refusal_with_citation_prefix_gives_insufficient_evidence(db, indexed_reports, monkeypatch):
    use_fake_llm(monkeypatch, "[1] [2] INSUFFICIENT_EVIDENCE")
    result = chat_service.answer_question(db, "lost circulation fluid losses")
    assert result["answer_type"] == "insufficient_evidence" and result["answer"] == INSUFFICIENT_MESSAGE


# ---------- retrieval modes and filters ----------
def test_keyword_search_finds_exact_well_codes(db, indexed_reports):
    results = retrieve(db, "NW-005", mode="bm25")
    assert results and all(r.chunk.well_code == "NW-005" for r in results)


def test_vector_mode_works_and_unknown_mode_is_rejected(db, indexed_reports):
    assert retrieve(db, "lost circulation", mode="vector")
    with pytest.raises(ValueError):
        retrieve(db, "lost circulation", mode="magic")


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_depth_filter_keeps_only_overlapping_chunks(db, indexed_reports, mode):
    incident = db.scalars(select(Incident)).first()
    depth = incident.depth_start
    results = retrieve(db, "incident drilling", mode=mode, min_score=0.0,
                       filters=SearchFilters(depth_range=(depth, depth)))
    assert results
    for item in results:
        assert item.chunk.depth_start <= depth <= item.chunk.depth_end


def test_hybrid_results_carry_both_scores(db, indexed_reports):
    results = retrieve(db, "lost circulation fluid losses", well_code=lost_circulation_well(db))
    assert results[0].vector_score is not None and results[0].keyword_score is not None


# ---------- chat with query analysis ----------
def test_well_code_in_the_question_becomes_a_filter(db, indexed_reports, monkeypatch):
    well_code = lost_circulation_well(db)
    use_fake_llm(monkeypatch, "Fluid losses were reported [1].")
    result = chat_service.answer_question(db, f"What lost circulation occurred in {well_code.lower()}?")
    assert result["analysis"]["well_codes"] == [well_code]
    assert result["sources"] and all(s["well_code"] == well_code for s in result["sources"])
    assert result["analysis"]["query_type"] == "incident_search"


def test_missing_terms_are_reported_in_notes(db, indexed_reports, monkeypatch):
    use_fake_llm(monkeypatch, "INSUFFICIENT_EVIDENCE")
    result = chat_service.answer_question(db, f"What was the mud weight in {lost_circulation_well(db)}?")
    assert "weight" in result["analysis"]["unmatched_terms"]
    assert any("weight" in note for note in result["notes"])


# ---------- evaluation harness ----------
def test_metric_functions():
    relevant = {2, 5}
    assert precision_at_k([1, 2, 3, 4, 5], relevant, 5) == 0.4
    assert recall_at_k([1, 2, 3], relevant, 3) == 0.5
    assert reciprocal_rank([9, 8, 2], relevant) == pytest.approx(1 / 3)
    assert hit_at_k([9, 8, 7], relevant, 3) == 0.0


def test_evaluation_runs_and_reports_valid_numbers(db, indexed_reports):
    corpus = corpus_document_ids(db)
    assert len(corpus) == 12
    questions = build_eval_questions(db, corpus)
    assert {q.kind for q in questions} == {"well_incident", "type_in_formation", "depth_interval"}
    assert all(q.relevant for q in questions)

    report = evaluate(db, questions, corpus, k=5)
    assert set(report["configs"]) == {"vector_only", "keyword_only", "hybrid", "hybrid_with_query_analysis"}
    for config in report["configs"].values():
        overall = config["overall"]
        assert overall["questions"] == len(questions)
        assert all(0.0 <= overall[key] <= 1.0 for key in ("hit_at_k", "precision_at_k", "recall_at_k", "mrr"))
    full = report["configs"]["hybrid_with_query_analysis"]["by_kind"]["well_incident"]
    assert full["hit_at_k"] >= 0.9   # the well filter plus keywords should nearly always find the right page