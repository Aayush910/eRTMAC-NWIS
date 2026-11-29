import pytest

from app.rag.keyword_index import BM25Index, ChunkMeta
from app.rag.query_processor import analyze_query


def test_well_codes_are_found_in_any_case():
    assert analyze_query("what happened in nw-001 and Nw-002?").well_codes == ["NW-001", "NW-002"]


def test_depth_between_in_metres():
    analysis = analyze_query("Which problems occurred between 1500 and 1800 metres?")
    assert analysis.depth_range == (1500.0, 1800.0)


def test_depth_range_in_feet_is_converted_and_noted():
    analysis = analyze_query("Problems between 5,000 and 6,000 ft")
    assert analysis.depth_range == pytest.approx((1524.0, 1828.8))
    assert any("feet to metres" in note for note in analysis.notes)


def test_depth_dash_range_and_reference():
    analysis = analyze_query("Incidents at 1500 - 1800 m MD")
    assert analysis.depth_range == (1500.0, 1800.0) and analysis.depth_reference == "MD"


def test_single_depth_and_numbers_without_units():
    assert analyze_query("What happened at 700 m?").depth_range == (700.0, 700.0)
    assert analyze_query("What happened in NW-001 at 1500?").depth_range is None


def test_incident_types_and_synonym_expansion():
    analysis = analyze_query("Which wells had lost circulation?")
    assert analysis.incident_types == ["Lost Circulation"]
    assert "loss of returns" in analysis.bm25_text and analysis.question in analysis.bm25_text


def test_nearby_question_is_flagged_and_radius_is_parsed():
    analysis = analyze_query("Which wells within 5 km of the proposed well had lost circulation?")
    assert analysis.wants_nearby and analysis.radius_km == 5.0
    assert analysis.notes == []   # distance handling now happens in the search pipeline, where the location is known


@pytest.mark.parametrize("question, expected", [
    ("Compare the drilling incidents of NW-001 and NW-002", "comparison"),
    ("Which nearby wells experienced lost circulation?", "nearby_wells"),
    ("Give an overview of NW-003", "well_summary"),
    ("Which wells had stuck pipe?", "incident_search"),
    ("What is the lithology of the Harbor Sandstone?", "geology"),
    ("hello there", "general"),
])
def test_query_classification(question, expected):
    assert analyze_query(question).query_type == expected


def index_with(formation="Kestrel Sandstone", well="NW-001"):
    return BM25Index([(ChunkMeta(1, 1, well, formation, None, None, None), "text about drilling")])


def test_formation_names_come_from_the_index():
    assert analyze_query("problems in the kestrel sandstone", index_with()).formation_terms == ["kestrel sandstone"]
    assert analyze_query("problems in sandstone formations").formation_terms == ["sandstone"]


def test_unknown_well_and_unmatched_words_are_reported():
    analysis = analyze_query("What was the mud weight in NW-099?", index_with())
    assert "weight" in analysis.unmatched_terms
    assert any("NW-099" in note for note in analysis.notes)