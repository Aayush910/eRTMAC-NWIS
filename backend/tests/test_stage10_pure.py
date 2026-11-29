"""Tests that need no database (plain asserts)."""
import time

from app.core import security
from app.services import report_service as rs

SECRET = "x" * 40


def test_password_hash_roundtrip():
    stored = security.hash_password("correct horse")
    assert stored.startswith("scrypt$") and "correct horse" not in stored
    assert security.verify_password("correct horse", stored)
    assert not security.verify_password("wrong", stored)
    assert security.hash_password("correct horse") != stored          # random salt


def test_verify_password_survives_garbage():
    for bad in ("", "plain", "scrypt$x$y", "bcrypt$1$2$3$4$5", None):
        assert security.verify_password("a", bad) is False


def test_token_roundtrip_and_rejections():
    token = security.create_access_token(42, SECRET, 5)
    assert security.decode_access_token(token, SECRET)["sub"] == "42"
    for bad_token, secret in ((token, "y" * 40), (token + "x", SECRET), ("nonsense", SECRET)):
        try:
            security.decode_access_token(bad_token, secret)
        except ValueError:
            continue
        raise AssertionError("an invalid token was accepted")


def test_expired_token_is_rejected():
    token = security.create_access_token(1, SECRET, -1)
    try:
        security.decode_access_token(token, SECRET)
    except ValueError:
        return
    raise AssertionError("an expired token was accepted")


def test_clean_handles_special_characters():
    assert rs.clean("a < b & c") == "a &lt; b &amp; c"
    assert rs.clean("depth \u2265 1500 \u2013 ok") == "depth &gt;= 1500 - ok"
    assert "?" in rs.clean("\u4e2d")                                  # unsupported characters do not crash


def _well():
    return {"well_code": "NW-001", "name": "Test <well>", "latitude": 25.0, "longitude": 71.0, "coordinate_crs": "WGS84",
            "total_depth": 2500, "depth_unit": "m", "depth_reference": "MD", "is_synthetic": True,
            "formations": [{"name": "Harbor Sandstone", "top_depth": 0, "base_depth": 900}],
            "lithology": [{"lithology_type": "sandstone", "depth_start": 0, "depth_end": 900}],
            "incidents": [{"incident_type": "Kick", "depth_start": 1650, "depth_end": None, "severity": "High",
                           "description": "Kick at 1650 m & shut-in \u2013 influx circulated out"}]}


def test_well_report_is_a_pdf_with_several_pages_worth_of_content():
    pdf = rs.build_well_report(_well())
    assert pdf.startswith(b"%PDF") and len(pdf) > 1500
    empty = dict(_well(), incidents=[], formations=[], lithology=[])
    assert rs.build_well_report(empty).startswith(b"%PDF")             # empty sections do not crash


def test_long_report_paginates():
    well = _well()
    well["incidents"] = [dict(well["incidents"][0], depth_start=i) for i in range(300)]
    assert rs.build_well_report(well).count(b"/Type /Page\n") + rs.build_well_report(well).count(b"/Type /Page ") >= 2


def test_nearby_and_query_reports():
    nearby = {"center": {"latitude": 25.0, "longitude": 71.0}, "radius_km": 10, "total_found": 1,
              "summary": {"nearest_km": 0.0, "farthest_km": 0.0, "total_incidents": 1}, "contains_synthetic_data": True,
              "notes": ["Proximity is not similarity."],
              "wells": [{"well_code": "NW-001", "distance_km": 0.0, "direction": "N", "total_depth": 2500, "status": "completed",
                         "incident_count": 1, "incident_types": {"Kick": 1}, "formations": ["Harbor Sandstone"]}]}
    assert rs.build_nearby_report(nearby).startswith(b"%PDF")
    query = {"id": 7, "question": "Which wells had a kick?", "answer": "NW-001 [1].\nSecond line.", "model_name": None,
             "latency_ms": 12.3, "created_at": "2026-11-29", "sources": [
                 {"number": 1, "document_name": "NW-001_report.pdf", "page_number": 3, "well_code": "NW-001",
                  "snippet": "Kick at 1650 m", "is_synthetic": True}]}
    assert rs.build_query_report(query).startswith(b"%PDF")
    assert rs.build_query_report(dict(query, sources=[], answer="")).startswith(b"%PDF")
