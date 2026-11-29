import pytest
from sqlalchemy import select

from app.database.models import Well
from app.database.seed import seed_synthetic_data
from app.intelligence import similarity as sim
from app.intelligence.similarity import WellProfile


def profile(code, formations=(), lithologies=(), depth=None, unit="m", incidents=None, lat=25.0, lon=71.0, well_id=1):
    return WellProfile(well_id=well_id, well_code=code, name=code, latitude=lat, longitude=lon, total_depth=depth,
                       depth_unit=unit, formations=sim._name_map(formations), lithologies=sim._name_map(lithologies),
                       incident_counts=incidents or {})


# ---------- scoring ----------
def test_identical_wells_score_one():
    a = profile("A", ["Dune", "Ridge"], ["sandstone"], 2000, incidents={"Kick": 2})
    b = profile("B", ["Ridge", "Dune"], ["Sandstone"], 2000, incidents={"Kick": 2})
    result = sim.geological_similarity(a, b)
    assert result["score"] == 1.0 and result["data_coverage"] == 1.0


def test_score_follows_the_documented_formula():
    a = profile("A", ["F1", "F2"], ["sand", "shale"], 2000)
    b = profile("B", ["F2", "F3"], ["sand"], 1000)
    # formations 1/3, lithology 1/2, depth 1/2
    expected = 0.5 * (1 / 3) + 0.3 * 0.5 + 0.2 * 0.5
    assert sim.geological_similarity(a, b)["score"] == pytest.approx(expected, abs=1e-4)


def test_score_is_symmetric_and_in_range():
    a = profile("A", ["F1", "F2"], ["sand"], 3000)
    b = profile("B", ["F2"], ["shale"], 1200)
    ab, ba = sim.geological_similarity(a, b)["score"], sim.geological_similarity(b, a)["score"]
    assert ab == ba and 0 <= ab <= 1


def test_disjoint_wells_score_zero_for_overlaps():
    a, b = profile("A", ["F1"], ["sand"], 1000), profile("B", ["F2"], ["shale"], 1000)
    c = sim.geological_similarity(a, b)["components"]
    assert c["formations"]["value"] == 0 and c["lithology"]["value"] == 0 and c["depth"]["value"] == 1


def test_missing_data_is_left_out_and_weights_rescaled():
    a, b = profile("A", ["F1", "F2"]), profile("B", ["F2"])       # formations only
    result = sim.geological_similarity(a, b)
    assert result["score"] == 0.5 and result["data_coverage"] == 0.5
    assert not result["components"]["lithology"]["used"] and not result["components"]["depth"]["used"]


def test_no_data_gives_no_score():
    result = sim.geological_similarity(profile("A"), profile("B"))
    assert result["score"] is None and result["data_coverage"] == 0


def test_depths_are_converted_to_metres():
    a, b = profile("A", depth=3000, unit="ft"), profile("B", depth=914.4, unit="m")
    assert sim.depth_ratio(a, b) == pytest.approx(1.0, abs=1e-6)
    assert sim.depth_ratio(profile("A", depth=100, unit="furlong"), b) is None
    assert sim.depth_ratio(profile("A", depth=0), b) is None


def test_behaviour_similarity_is_separate_from_the_geological_score():
    a = profile("A", ["F1"], incidents={"Kick": 2, "Stuck Pipe": 1})
    b = profile("B", ["F1"], incidents={"Kick": 1})
    pair = sim.pair_comparison(a, b)
    assert pair["geological_similarity"]["score"] == 1.0
    assert 0 < pair["behaviour_similarity"] < 1 and pair["shared_incident_types"] == ["Kick"]
    assert sim.pair_comparison(profile("A", ["F1"]), b)["behaviour_similarity"] is None


def test_compare_profiles_builds_matrices_and_checks_the_count():
    p = [profile("A", ["F1", "F2"], incidents={"Kick": 1}, well_id=1),
         profile("B", ["F2"], incidents={"Kick": 3}, well_id=2),
         profile("C", ["F3"], well_id=3)]
    result = sim.compare_profiles(p)
    assert len(result["pairs"]) == 3
    assert result["formation_matrix"]["F2"] == ["A", "B"]
    assert result["incident_matrix"] == {"Kick": {"A": 1, "B": 3}}
    with pytest.raises(ValueError):
        sim.compare_profiles(p[:1])
    with pytest.raises(ValueError):
        sim.compare_profiles([profile(str(i), well_id=i) for i in range(6)])


def test_ranking_order_filters_and_ties():
    target = profile("T", ["F1", "F2"], ["sand"], 2000, lat=25.0, lon=71.0)
    near = profile("N", ["F1", "F2"], ["sand"], 2000, lat=25.01, lon=71.0, well_id=2)
    far = profile("F", ["F1", "F2"], ["sand"], 2000, lat=26.0, lon=71.0, well_id=3)
    weak = profile("W", ["F9"], ["shale"], 500, well_id=4)
    unknown = profile("U", well_id=5)
    ranked = sim.rank_profiles(target, [weak, far, near, unknown])
    assert [r["well_code"] for r in ranked["similar_wells"]] == ["N", "F", "W"]    # tie broken by distance; U has no data
    assert [r["well_code"] for r in sim.rank_profiles(target, [far, near], radius_km=5)["similar_wells"]] == ["N"]
    assert [r["well_code"] for r in sim.rank_profiles(target, [weak, near], min_score=0.5)["similar_wells"]] == ["N"]
    assert sim.rank_profiles(target, [far, near], limit=1)["returned"] == 1


# ---------- database and API ----------
@pytest.fixture()
def wells(db):
    seed_synthetic_data(db)
    return list(db.scalars(select(Well).order_by(Well.well_code)))


def test_compare_wells_from_the_database(db, wells):
    ids = [w.id for w in wells[:3]]
    result = sim.compare_wells(db, ids)
    assert [w["well_id"] for w in result["wells"]] == ids and len(result["pairs"]) == 3
    for pair in result["pairs"]:
        score = pair["geological_similarity"]["score"]
        assert score is None or 0 <= score <= 1
    assert result["contains_synthetic_data"] and any("synthetic" in n.lower() for n in result["notes"])


def test_compare_errors(db, wells):
    with pytest.raises(sim.WellNotFoundError):
        sim.compare_wells(db, [wells[0].id, 99999])
    with pytest.raises(ValueError):
        sim.compare_wells(db, [wells[0].id, wells[0].id])      # repeats collapse to one well


def test_similar_wells_are_sorted_and_exclude_the_target(db, wells):
    result = sim.similar_wells(db, wells[0].id, limit=50)
    codes = [r["well_code"] for r in result["similar_wells"]]
    assert wells[0].well_code not in codes
    scores = [r["similarity"] for r in result["similar_wells"]]
    assert scores == sorted(scores, reverse=True)
    with pytest.raises(sim.WellNotFoundError):
        sim.similar_wells(db, 99999)


def test_api_endpoints(client, db, wells):
    first, second = wells[0], wells[1]
    ok = client.get("/wells/compare", params=[("well_ids", first.id), ("well_ids", second.id)])
    assert ok.status_code == 200 and len(ok.json()["pairs"]) == 1
    assert client.get("/wells/compare", params=[("well_ids", first.id)]).status_code == 422
    assert client.get("/wells/compare", params=[("well_ids", first.id), ("well_ids", 99999)]).status_code == 404
    assert client.get("/wells/compare").status_code == 422

    similar = client.get(f"/wells/{first.id}/similar", params={"limit": 3})
    assert similar.status_code == 200 and len(similar.json()["similar_wells"]) <= 3
    assert client.get("/wells/99999/similar").status_code == 404
    assert client.get(f"/wells/{first.id}/similar", params={"min_score": 2}).status_code == 422
    assert client.get(f"/wells/{first.id}").status_code == 200       # the wells router still works
