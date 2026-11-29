import math

import pytest
from sqlalchemy import select

from app.config import settings
from app.database.models import Well
from app.database.seed import seed_synthetic_data
from app.intelligence.distance_calculator import (
    bounding_box, compass_point, haversine_km, initial_bearing_deg, validate_coordinates,
)
from app.intelligence.nearby_wells import find_nearby_wells


def in_ranges(lon, ranges):
    return ranges is None or any(low <= lon <= high for low, high in ranges)


# ---------- distance maths ----------
def test_haversine_known_distances():
    assert haversine_km(0, 0, 0, 0) == 0.0
    assert haversine_km(0, 0, 0, 1) == pytest.approx(111.195, abs=0.01)           # one degree on the equator
    assert haversine_km(0, 0, 0, 90) == pytest.approx(10007.54, abs=0.5)          # a quarter of the circumference
    assert haversine_km(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343.5, abs=1.5)   # London - Paris


def test_haversine_is_symmetric_and_handles_the_antimeridian_and_poles():
    assert haversine_km(25, 71, 26, 72) == pytest.approx(haversine_km(26, 72, 25, 71))
    assert haversine_km(0, 179.5, 0, -179.5) == pytest.approx(111.195, abs=0.01)
    assert haversine_km(89, 0, 89, 180) == pytest.approx(2 * 111.195, abs=0.05)      # over the pole


def test_bearings_and_compass_points():
    assert initial_bearing_deg(0, 0, 1, 0) == pytest.approx(0, abs=1e-6)
    assert initial_bearing_deg(0, 0, 0, 1) == pytest.approx(90, abs=1e-6)
    assert initial_bearing_deg(1, 0, 0, 0) == pytest.approx(180, abs=1e-6)
    assert initial_bearing_deg(0, 1, 0, 0) == pytest.approx(270, abs=1e-6)
    for bearing, name in [(0, "N"), (22.4, "N"), (22.6, "NE"), (90, "E"), (135, "SE"),
                          (180, "S"), (225, "SW"), (270, "W"), (315, "NW"), (359.9, "N")]:
        assert compass_point(bearing) == name


@pytest.mark.parametrize("lat, lon", [(91, 0), (-91, 0), (0, 181), (0, -181), (math.nan, 0), (0, math.inf)])
def test_invalid_coordinates_are_rejected(lat, lon):
    with pytest.raises(ValueError):
        validate_coordinates(lat, lon)


def test_coordinates_on_the_limits_are_valid():
    validate_coordinates(90, 180)
    validate_coordinates(-90, -180)


# ---------- bounding box ----------
def test_bounding_box_contains_every_point_inside_the_radius():
    lat0, lon0, radius = 25.0, 71.0, 50.0
    lat_min, lat_max, ranges = bounding_box(lat0, lon0, radius)
    steps = [i / 20 for i in range(-30, 31)]
    for dlat in steps:
        for dlon in steps:
            lat, lon = lat0 + dlat, lon0 + dlon
            if haversine_km(lat0, lon0, lat, lon) <= radius:
                assert lat_min <= lat <= lat_max and in_ranges(lon, ranges)


def test_bounding_box_wraps_at_the_antimeridian():
    _, _, ranges = bounding_box(0.0, 179.9, 50.0)
    assert len(ranges) == 2 and in_ranges(-179.8, ranges) and in_ranges(179.95, ranges)
    _, _, ranges = bounding_box(0.0, -179.9, 50.0)
    assert len(ranges) == 2 and in_ranges(179.8, ranges)


def test_bounding_box_has_no_longitude_limit_near_a_pole():
    assert bounding_box(89.9, 10.0, 50.0)[2] is None


# ---------- nearby search on the synthetic wells ----------
@pytest.fixture()
def wells(db):
    seed_synthetic_data(db)
    return list(db.scalars(select(Well).order_by(Well.well_code)))


def brute_force(wells, lat, lon, radius):
    pairs = [(haversine_km(lat, lon, w.latitude, w.longitude), w.well_code) for w in wells]
    return sorted(p for p in pairs if p[0] <= radius)


@pytest.mark.parametrize("radius", [0.01, 3, 8, 25, 60, 500])
def test_search_matches_a_brute_force_calculation(db, wells, radius):
    center = wells[0]
    result = find_nearby_wells(db, center.latitude, center.longitude, radius)
    expected = brute_force(wells, center.latitude, center.longitude, radius)
    assert [w.well_code for w in result.wells] == [code for _, code in expected]
    assert [w.distance_km for w in result.wells] == pytest.approx([d for d, _ in expected], abs=0.001)
    assert result.total_found == len(expected)
    distances = [w.distance_km for w in result.wells]
    assert distances == sorted(distances)


def test_well_details_are_filled_in(db, wells):
    result = find_nearby_wells(db, wells[0].latitude, wells[0].longitude, 0.01)
    well = result.wells[0]
    assert well.well_code == wells[0].well_code and well.distance_km == 0.0
    assert well.formations == [f.name for f in wells[0].formations]
    assert well.incident_count == len(wells[0].incidents) == sum(well.incident_types.values())
    assert well.direction in ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    assert well.is_synthetic and well.document_count == 0


def test_filters_match_what_the_database_contains(db, wells):
    center = wells[0]
    where = (center.latitude, center.longitude, 500)

    incident_type = center.incidents[0].incident_type
    got = {w.well_code for w in find_nearby_wells(db, *where, incident_type=incident_type).wells}
    assert got == {w.well_code for w in wells if any(i.incident_type == incident_type for i in w.incidents)}

    got = {w.well_code for w in find_nearby_wells(db, *where, formation="orrin").wells}   # case-insensitive
    assert got == {w.well_code for w in wells if any("orrin" in f.name.lower() for f in w.formations)}

    got = {w.well_code for w in find_nearby_wells(db, *where, lithology="DOLOMITE").wells}
    assert got == {w.well_code for w in wells if any(r.lithology_type == "dolomite" for r in w.lithology_records)}

    got = {w.well_code for w in find_nearby_wells(db, *where, status="completed").wells}
    assert got == {w.well_code for w in wells if w.status and "completed" in w.status.lower()}


def test_exclude_and_limit(db, wells):
    center = wells[0]
    result = find_nearby_wells(db, center.latitude, center.longitude, 500, exclude_well_id=center.id, limit=3)
    assert center.well_code not in {w.well_code for w in result.wells}
    assert len(result.wells) == 3 and result.total_found == 11


def test_summary_counts_match_the_wells(db, wells):
    result = find_nearby_wells(db, wells[0].latitude, wells[0].longitude, 500)
    summary = result.summary
    assert summary.wells_found == result.total_found == 12
    assert summary.total_incidents == sum(len(w.incidents) for w in wells)
    assert sum(summary.incident_counts.values()) == summary.total_incidents
    assert summary.nearest_km == 0.0 and summary.farthest_km == max(w.distance_km for w in result.wells)


def test_empty_result_and_notes(db, wells):
    result = find_nearby_wells(db, 0.0, 0.0, 10)
    assert result.wells == [] and result.summary.nearest_km is None
    assert any("No registered wells" in note for note in result.notes)


def test_synthetic_and_other_coordinate_systems_are_flagged(db, wells):
    wells[0].coordinate_crs = "NAD27"
    db.commit()
    result = find_nearby_wells(db, wells[0].latitude, wells[0].longitude, 500)
    assert result.contains_synthetic_data
    assert any("fictional" in note for note in result.notes)
    assert any("NAD27" in note for note in result.notes)
    assert any("geological similarity" in note for note in result.notes)


@pytest.mark.parametrize("lat, lon, radius", [(95, 0, 10), (0, 190, 10), (0, 0, 0), (0, 0, -5)])
def test_invalid_search_arguments_are_rejected(db, wells, lat, lon, radius):
    with pytest.raises(ValueError):
        find_nearby_wells(db, lat, lon, radius)


def test_radius_above_the_maximum_is_rejected(db, wells):
    with pytest.raises(ValueError):
        find_nearby_wells(db, 25, 71, settings.nearby_max_radius_km + 1)


# ---------- API ----------
def first_well(db):
    return db.scalars(select(Well).order_by(Well.well_code)).first()


def test_nearby_endpoint(client, db):
    well = first_well(db)
    response = client.get("/wells/nearby", params={
        "latitude": well.latitude, "longitude": well.longitude, "radius_km": 500})
    assert response.status_code == 200
    body = response.json()
    assert body["center"]["latitude"] == well.latitude and body["radius_km"] == 500
    assert body["wells"][0]["well_code"] == well.well_code and body["wells"][0]["distance_km"] == 0.0
    distances = [w["distance_km"] for w in body["wells"]]
    assert distances == sorted(distances)
    assert body["total_found"] == body["returned"] == 12 and body["contains_synthetic_data"] is True


@pytest.mark.parametrize("params", [
    {"latitude": 95, "longitude": 0},
    {"latitude": 0, "longitude": 190},
    {"latitude": 0, "longitude": 0, "radius_km": 0},
    {"latitude": 0, "longitude": 0, "radius_km": 100000},
    {"latitude": 0, "longitude": 0, "incident_type": "Not A Type"},
    {"latitude": 0},
])
def test_nearby_endpoint_rejects_bad_input(client, params):
    assert client.get("/wells/nearby", params=params).status_code == 422


def test_nearby_endpoint_filters_and_limit(client, db):
    well = first_well(db)
    where = {"latitude": well.latitude, "longitude": well.longitude, "radius_km": 500}
    limited = client.get("/wells/nearby", params={**where, "limit": 2}).json()
    assert limited["returned"] == 2 and limited["total_found"] == 12
    incident_type = well.incidents[0].incident_type
    filtered = client.get("/wells/nearby", params={**where, "incident_type": incident_type}).json()
    assert filtered["filters_applied"] == {"incident_type": incident_type}
    assert all(incident_type in w["incident_types"] for w in filtered["wells"])


def test_offset_wells_endpoint_excludes_the_well_itself(client, db):
    well = first_well(db)
    body = client.get(f"/wells/{well.id}/nearby", params={"radius_km": 500}).json()
    assert body["center"]["label"] == well.well_code
    assert well.well_code not in {w["well_code"] for w in body["wells"]} and body["total_found"] == 11
    assert client.get("/wells/99999/nearby").status_code == 404
    assert client.get(f"/wells/{well.id}").status_code == 200   # the detail route still works