"""Shared test fixtures. Tests use a throwaway in-memory database,
so they never touch your real data/nwis.db."""
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.connection import create_db_engine, get_db
from app.database.models import Base
from app.database.seed import seed_synthetic_data
from app.main import app


@pytest.fixture()
def engine():
    # StaticPool: every connection shares the same in-memory database.
    engine = create_db_engine("sqlite://", poolclass=StaticPool)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture()
def db(engine):
    with sessionmaker(bind=engine)() as session:
        yield session


@pytest.fixture()
def client(engine):
    TestSession = sessionmaker(bind=engine)
    with TestSession() as session:
        seed_synthetic_data(session)

    def override_get_db():
        session = TestSession()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()