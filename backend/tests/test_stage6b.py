import pytest

from app.config import settings
from app.core.exceptions import LLMUnavailableError  # noqa: F401
from app.ingestion.pipeline import ingest_document
from app.rag import domain, generator
from app.rag import reranker as reranker_module
from app.rag.decomposition import build_plan
from app.rag.evaluation import (
    build_eval_questions, build_unanswerable_questions, corpus_document_ids,
    evaluate_comparison, evaluate_gate, suggest_threshold,
)
from app.rag.evidence_gate import decide
from app.rag.hybrid_search import SearchFilters
from app.rag.keyword_index import BM25Index, ChunkMeta
from app.rag.prompt_templates import INSUFFICIENT_MESSAGE
from app.rag.query_processor import analyze_query
from app.rag.retriever import retrieve
from app.rag.search_pipeline import run_search
from app.services import chat_service, indexing_service

QUESTION = "lost circulation fluid losses"


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    monkeypatch.setattr(settings, "raw_dir", str(path))
    return path


def add_text_document(db, name, text):
    """Ingest and index a small TXT document."""
    document = ingest_document(db, filename=name, content=text.encode(), is_synthetic=True, data_source="test")
    assert document.status == "extracted", document.error_message
    indexing_service.index_document(db, document.id)
    return document


class ShortestFirstReranker:
    def score(self, query, passages):
        return [-float(len(p)) for p in passages]


class ConstantReranker:
    def __init__(self, value):
        self.value = value

    def score(self, query, passages):
        return [self.value] * len(passages)


# ---------- domain parameters ----------
def test_requested_parameters_are_detected_by_whole_word():
    assert domain.requested_parameters("What was the mud weight used in NW-001?") == ["mud weight"]
    assert domain.requested_parameters("Which wells had lost circulation?") == []
    assert domain.requested_parameters("How far did the string drop?") == []   # "rop" must not match "drop"


def test_parameters_supported_splits_present_and_missing():
    present, missing = domain.parameters_supported(
        ["mud weight", "torque"], ["Mud weight was 1.2 sg.", "Nothing else."])
    assert present == ["mud weight"] and missing == ["torque"]


def test_used_is_no_longer_reported_as_an_unmatched_word():
    index = BM25Index([(ChunkMeta(1, 1, "NW-001", None, None, None, None), "Mud pump failure caused a delay.")])
    assert index.unmatched_terms("What was the mud weight used in NW-001?") == ["weight"]


# ---------- evidence gate ----------
def test_gate_refuses_a_parameter_the_documents_never_mention(db, indexed_reports):
    outcome = run_search(db, "What was the mud weight used in NW-001?")
    assert outcome.retrieved                       # passages were found...
    assert outcome.gate.refuse and outcome.gate.reason == "parameter_missing"   # ...but they cannot answer this
    assert outcome.gate.detail == "mud weight"


def test_gate_lets_normal_questions_through(db, indexed_reports):
    assert not run_search(db, QUESTION).gate.refuse


def test_gate_passes_with_a_note_when_only_some_parameters_are_missing(db, indexed_reports):
    add_text_document(db, "mw.txt", "Daily note for NW-003. Mud weight was 1.2 sg while drilling at 900 m MD.\n")
    outcome = run_search(db, "What was the mud weight and the formation pressure in NW-003?")
    assert not outcome.gate.refuse
    assert any("formation pressure" in note for note in outcome.notes)


def test_unknown_well_gives_no_evidence(db, indexed_reports):
    outcome = run_search(db, "What incidents occurred in NW-901?")
    assert outcome.retrieved == [] and outcome.gate.reason == "no_evidence"
    assert any("NW-901" in note for note in outcome.notes)


def test_chat_does_not_call_the_llm_when_a_parameter_is_missing(db, indexed_reports, monkeypatch):
    def must_not_run(system_prompt, user_prompt, client=None):
        raise AssertionError("The LLM must not be called")

    monkeypatch.setattr(generator, "generate", must_not_run)
    result = chat_service.answer_question(db, "What was the mud weight used in NW-001?")
    assert result["answer_type"] == "insufficient_evidence" and result["refusal_reason"] == "parameter_missing"
    assert result["answer"].startswith(INSUFFICIENT_MESSAGE) and "mud weight" in result["answer"]
    assert result["sources"] and all(s["cited"] is False for s in result["sources"])


# ---------- decomposition ----------
def test_comparison_plan_searches_each_well_separately():
    analysis = analyze_query("Compare the drilling incidents of NW-001 and NW-002")
    plan = build_plan(analysis, SearchFilters(well_codes=analysis.well_codes), top_k=6)
    assert plan.balanced
    assert [sub.filters.well_codes for sub in plan.subqueries] == [["NW-001"], ["NW-002"]]
    assert all(sub.top_k == 3 for sub in plan.subqueries)


def test_single_topic_question_has_one_unbalanced_step():
    analysis = analyze_query("Which wells had lost circulation?")
    plan = build_plan(analysis, SearchFilters(), top_k=6)
    assert not plan.balanced and len(plan.subqueries) == 1


def test_comparison_results_cover_both_wells(db, indexed_reports):
    outcome = run_search(db, "Compare the drilling incidents of NW-001 and NW-002")
    wells = [r.chunk.well_code for r in outcome.retrieved]
    assert {"NW-001", "NW-002"} <= set(wells)
    assert wells[0] != wells[1]                                  # interleaved, not one well after the other
    assert any("separately" in step for step in outcome.plan.steps)


# ---------- near duplicates ----------
BASE = "Daily note for NW-003. Kick detected at {depth} m MD in the Harbor Sandstone. The well was shut in and the influx circulated {tail}.\n"


def test_near_duplicates_in_other_documents_are_collapsed(db, raw_dir):
    add_text_document(db, "a.txt", BASE.format(depth=900, tail="out"))
    add_text_document(db, "b.txt", BASE.format(depth=900, tail="oot"))   # like an OCR copy with one wrong word
    results = retrieve(db, "kick Harbor Sandstone")
    assert len(results) == 1
    assert {results[0].chunk.document.original_filename, *results[0].also_in} == {"a.txt", "b.txt"}


def test_similar_text_at_a_different_depth_is_not_collapsed(db, raw_dir):
    add_text_document(db, "a.txt", BASE.format(depth=900, tail="out"))
    add_text_document(db, "c.txt", BASE.format(depth=950, tail="out"))   # a different event
    assert len(retrieve(db, "kick Harbor Sandstone")) == 2


# ---------- reranker ----------
def test_reranker_reorders_and_records_scores(db, indexed_reports, monkeypatch):
    monkeypatch.setattr(reranker_module, "get_reranker", lambda: ShortestFirstReranker())
    scores = [r.rerank_score for r in retrieve(db, QUESTION, top_k=4, rerank=True)]
    assert scores and None not in scores and scores == sorted(scores, reverse=True)
    assert all(r.rerank_score is None for r in retrieve(db, QUESTION, top_k=4, rerank=False))


def test_gate_refuses_when_rerank_scores_are_below_the_threshold(db, indexed_reports, monkeypatch):
    monkeypatch.setattr(settings, "rerank_min_score", 0.5)
    monkeypatch.setattr(reranker_module, "get_reranker", lambda: ConstantReranker(0.1))
    decision = decide(QUESTION, retrieve(db, QUESTION, rerank=True))
    assert decision.refuse and decision.reason == "low_relevance"

    monkeypatch.setattr(reranker_module, "get_reranker", lambda: ConstantReranker(0.9))
    assert not decide(QUESTION, retrieve(db, QUESTION, rerank=True)).refuse


# ---------- evaluation ----------
def test_gate_evaluation_on_answerable_and_unanswerable_questions(db, indexed_reports):
    corpus = corpus_document_ids(db)
    answerable = build_eval_questions(db, corpus)
    unanswerable = build_unanswerable_questions(db, corpus)
    assert {q.kind for q in unanswerable} == {"missing_parameter", "unknown_well"}

    result = evaluate_gate(db, answerable, unanswerable, corpus, k=5)
    assert result["unanswerable"]["refusal_rate"] == 1.0, result["unanswerable"]["not_refused"]
    assert result["answerable"]["refusal_rate"] == 0.0, result["answerable"]["wrongly_refused"]


def test_comparison_evaluation_reports_both_strategies(db, indexed_reports):
    report = evaluate_comparison(db, corpus_document_ids(db), k=6, max_pairs=3)
    assert report["pairs"] == 3
    assert report["decomposed"]["both_wells_rate"] == 1.0
    assert 0.0 <= report["single_search"]["minority_share"] <= 0.5


def test_threshold_suggestion_separates_clean_groups():
    best = suggest_threshold([0.8, 0.9, 0.7], [0.1, 0.2])
    assert best["balanced_accuracy"] == 1.0 and 0.2 < best["threshold"] <= 0.7
    assert suggest_threshold([], [0.1]) == {}