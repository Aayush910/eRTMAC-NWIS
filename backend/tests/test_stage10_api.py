import pytest
from sqlalchemy import select

from app.config import settings
from app.database.models import Well
from app.database.seed import seed_synthetic_data
from app.services import auth_service

PASSWORD = "S3cure-pass!"


@pytest.fixture()
def seeded(db):
    if db.scalars(select(Well)).first() is None:
        seed_synthetic_data(db)
    return db


def register(client, login="admin@example.com", headers=None):
    return client.post("/auth/register", json={"login": login, "password": PASSWORD, "full_name": "Test"}, headers=headers)


def token(client, login="admin@example.com"):
    response = client.post("/auth/login", data={"username": login, "password": PASSWORD})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_user_fields_are_detected():
    fields = auth_service.detected_fields()
    assert fields["password"] and (fields["email"] or fields["username"]), fields


def test_first_account_becomes_admin_and_can_log_in(client):
    created = register(client)
    assert created.status_code == 201, created.text
    assert created.json()["role"] in (auth_service.ADMIN_ROLE, None)
    me = client.get("/auth/me", headers=token(client))
    assert me.status_code == 200 and me.json()["login"] == "admin@example.com"


def test_wrong_password_and_unknown_user_are_rejected(client):
    register(client)
    assert client.post("/auth/login", data={"username": "admin@example.com", "password": "nope-nope-1"}).status_code == 401
    assert client.post("/auth/login", data={"username": "ghost@example.com", "password": PASSWORD}).status_code == 401


def test_only_admin_can_add_more_accounts_and_short_passwords_fail(client):
    register(client)
    assert register(client, "second@example.com").status_code == 403
    assert register(client, "second@example.com", headers=token(client)).status_code == 201
    assert register(client, "second@example.com", headers=token(client)).status_code == 409   # duplicate
    short = client.post("/auth/register", json={"login": "third@example.com", "password": "short"}, headers=token(client))
    assert short.status_code == 422


def test_bad_token_is_rejected_even_when_login_is_optional(client):
    assert client.get("/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401
    assert client.get("/dashboard/summary", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_login_is_optional_by_default_and_required_when_switched_on(client, monkeypatch):
    assert client.get("/dashboard/summary").status_code == 200
    register(client)
    headers = token(client)
    monkeypatch.setattr(settings, "auth_required", True)
    assert client.get("/dashboard/summary").status_code == 401
    assert client.get("/wells").status_code == 401                       # needs the main.py edit
    assert client.get("/health").status_code == 200                      # health stays open
    assert client.get("/dashboard/summary", headers=headers).status_code == 200
    assert client.get("/wells", headers=headers).status_code == 200


def test_dashboard_summary_and_map(client, seeded):
    body = client.get("/dashboard/summary").json()
    assert body["wells"]["total"] == len(client.get("/dashboard/map").json()["markers"]) >= 1
    assert body["incidents"]["total"] == sum(body["incidents"]["by_type"].values())
    assert body["wells"]["synthetic"] <= body["wells"]["total"]
    marker = client.get("/dashboard/map").json()["markers"][0]
    assert {"latitude", "longitude", "incident_count", "well_code"} <= set(marker)


def test_pdf_reports(client, seeded):
    well = seeded.scalars(select(Well).order_by(Well.well_code)).first()
    response = client.get(f"/reports/well/{well.id}")
    assert response.status_code == 200 and response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF") and well.well_code in response.headers["content-disposition"]
    nearby = client.get("/reports/nearby", params={"latitude": well.latitude, "longitude": well.longitude, "radius_km": 50})
    assert nearby.status_code == 200 and nearby.content.startswith(b"%PDF")
    assert client.get("/reports/well/99999").status_code == 404
    assert client.get("/reports/query/99999").status_code == 404
    assert client.get("/reports/nearby", params={"latitude": 95, "longitude": 0}).status_code == 422
