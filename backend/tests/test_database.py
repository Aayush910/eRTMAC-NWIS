import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.database.models import Formation, Incident, LithologyRecord, Well
from app.database.seed import seed_synthetic_data


def count(db, model, *conditions):
    return db.scalar(select(func.count()).select_from(model).where(*conditions))


def make_well(**overrides):
    values = dict(well_code="TEST-001", name="Test", latitude=25.0,
                  longitude=71.0, data_source="test", is_synthetic=True)
    values.update(overrides)
    return Well(**values)


def test_seed_creates_only_labeled_synthetic_data(db):
    result = seed_synthetic_data(db)
    assert result["skipped"] is False
    assert count(db, Well) == 12
    assert count(db, Well, Well.is_synthetic.is_(False)) == 0
    assert count(db, Incident) > 0
    for well in db.scalars(select(Well)):
        assert len(well.formations) >= 4
        assert well.total_depth == well.formations[-1].base_depth


def test_seed_is_idempotent(db):
    seed_synthetic_data(db)
    second = seed_synthetic_data(db)
    assert second["skipped"] is True
    assert count(db, Well) == 12


def test_invalid_latitude_is_rejected(db):
    db.add(make_well(latitude=95))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_foreign_keys_are_enforced(db):
    db.add(Incident(well_id=9999, incident_type="Kick", depth_start=100.0,
                    description="x", data_source="test", is_synthetic=True))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_deleting_a_well_removes_its_children(db):
    seed_synthetic_data(db)
    well = db.scalars(select(Well)).first()
    well_id = well.id
    db.delete(well)
    db.commit()
    assert count(db, Formation, Formation.well_id == well_id) == 0
    assert count(db, LithologyRecord, LithologyRecord.well_id == well_id) == 0
    assert count(db, Incident, Incident.well_id == well_id) == 0


def test_duplicate_well_code_is_rejected(db):
    db.add(make_well())
    db.commit()
    db.add(make_well())
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()


def test_provenance_is_required(db):
    db.add(Well(well_code="X-1", name="X", latitude=1.0, longitude=1.0))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()