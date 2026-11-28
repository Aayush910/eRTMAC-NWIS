def test_list_wells(client):
    response = client.get("/wells")
    assert response.status_code == 200
    wells = response.json()
    assert len(wells) == 12
    assert all(w["is_synthetic"] for w in wells)


def test_well_detail_includes_geology_and_incidents(client):
    first = client.get("/wells").json()[0]
    response = client.get(f"/wells/{first['id']}")
    assert response.status_code == 200
    body = response.json()
    assert len(body["formations"]) >= 4
    assert len(body["lithology_records"]) >= 4
    assert "incidents" in body


def test_unknown_well_returns_404(client):
    assert client.get("/wells/99999").status_code == 404