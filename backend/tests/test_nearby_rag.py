import pytest
from sqlalchemy import select

from app.database.models import Well
from app.intelligence.nearby_wells import Location
from app.rag import generator
from app.rag.generator import Generation
from app.rag.search_pipeline import run_search
from app.services import chat_service


def ordered_wells(db):
    return list(db.scalars(select(Well).order_by(Well.well_code)))


def use_fake_llm(monkeypatch, text):
    def fake(system_prompt, user_prompt, client=None):
        return Generation(text=text, model="fake-llm", latency_ms=1.0)
    monkeypatch.setattr(generator, "generate", fake)


def test_location_restricts_the_search_to_wells_within_the_radius(db, indexed_reports):
    well = ordered_wells(db)[0]
    outcome = run_search(db, "drilling incidents", location=Location(well.latitude, well.longitude, 0.01))
    assert outcome.nearby["wells_found"] == 1 and outcome.nearby["distances_km"][well.well_code] == 0.0
    assert outcome.retrieved and {r.chunk.well_code for r in outcome.retrieved} == {well.well_code}
    assert any("Haversine" in step for step in outcome.plan.steps)
    assert any(well.well_code in note and "km" in note for note in outcome.notes)


def test_no_wells_in_range_refuses_instead_of_searching_everything(db, indexed_reports, monkeypatch):
    def must_not_run(system_prompt, user_prompt, client=None):
        raise AssertionError("The LLM must not be called")

    monkeypatch.setattr(generator, "generate", must_not_run)
    where = Location(0.0, 0.0, 5.0)
    outcome = run_search(db, "Which wells had lost circulation?", location=where)
    assert outcome.retrieved == [] and outcome.gate.reason == "no_nearby_wells"

    result = chat_service.answer_question(db, "Which wells had lost circulation?", location=where)
    assert result["answer_type"] == "insufficient_evidence" and result["refusal_reason"] == "no_nearby_wells"
    assert "5 km" in result["answer"] and result["sources"] == []


def test_a_named_well_outside_the_radius_is_excluded_with_a_note(db, indexed_reports):
    first, second = ordered_wells(db)[:2]
    outcome = run_search(db, f"What happened in {second.well_code}?",
                         location=Location(first.latitude, first.longitude, 0.01))
    assert outcome.gate.reason == "no_nearby_wells" and outcome.retrieved == []
    assert any("outside" in note for note in outcome.notes)


def test_nearby_question_without_a_location_is_flagged(db, indexed_reports):
    outcome = run_search(db, "Which nearby wells had lost circulation?")
    assert outcome.nearby is None
    assert any("no proposed well location" in note.lower() for note in outcome.notes)


def test_request_radius_wins_over_the_radius_in_the_question(db, indexed_reports):
    well = ordered_wells(db)[0]
    outcome = run_search(db, "Which wells within 5 km had lost circulation?",
                         location=Location(well.latitude, well.longitude, 500))
    assert outcome.nearby["radius_km"] == 500
    assert any("instead of" in note for note in outcome.notes)


def test_a_set_of_nearby_wells_is_searched_as_one_group(db, indexed_reports):
    well = ordered_wells(db)[0]
    outcome = run_search(db, "Which nearby wells had lost circulation?",
                         location=Location(well.latitude, well.longitude, 500))
    assert outcome.nearby["wells_found"] == 12
    assert len(outcome.plan.subqueries) == 1 and not outcome.plan.balanced


def test_sources_carry_the_distance_to_the_proposed_location(db, indexed_reports, monkeypatch):
    well = ordered_wells(db)[0]
    use_fake_llm(monkeypatch, "Fluid losses were reported [1].")
    result = chat_service.answer_question(
        db, "lost circulation fluid losses", location=Location(well.latitude, well.longitude, 500))
    assert result["sources"] and all(s["distance_km"] is not None for s in result["sources"])
    assert result["analysis"]["nearby_search"]["wells_found"] == 12
    assert result["analysis"]["filters_applied"]["nearby"]["radius_km"] == 500


def test_chat_api_accepts_a_location_and_validates_it(client, db):
    well = ordered_wells(db)[0]
    payload = {"question": "lost circulation", "proposed_location": {
        "latitude": well.latitude, "longitude": well.longitude, "radius_km": 5}}
    response = client.post("/chat/ask", json=payload)      # nothing is indexed, so no LLM is needed
    assert response.status_code == 200
    assert response.json()["analysis"]["nearby_search"]["wells_found"] >= 1

    bad = {"question": "lost circulation", "proposed_location": {"latitude": 95, "longitude": 0}}
    assert client.post("/chat/ask", json=bad).status_code == 422