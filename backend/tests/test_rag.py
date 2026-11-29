import json

import httpx
import pytest
from sqlalchemy import select

from app.config import settings
from app.core.exceptions import LLMUnavailableError
from app.database.models import Incident, QueryHistory
from app.database.seed import seed_synthetic_data
from app.database.synthetic_reports import generate_reports
from app.ingestion.pipeline import ingest_document
from app.rag import generator
from app.rag.context_builder import build_context
from app.rag.generator import Generation
from app.rag.prompt_templates import INSUFFICIENT_MESSAGE
from app.rag.response_validator import validate_answer
from app.rag.retriever import retrieve
from app.services import chat_service, indexing_service

EVIDENCE = ("[1] Document: NW-001_report.pdf | Page: 3 | Well: NW-001 | Depth: 700-711 m MD\n"
            "Lost circulation occurred at 700 m MD.")
QUESTION = "lost circulation fluid losses"


@pytest.fixture()
def raw_dir(tmp_path, monkeypatch):
    path = tmp_path / "raw"
    monkeypatch.setattr(settings, "raw_dir", str(path))
    return path


@pytest.fixture()
def indexed(db, raw_dir, tmp_path):
    """All 12 synthetic reports ingested AND indexed."""
    seed_synthetic_data(db)
    generate_reports(db, tmp_path / "pdfs")
    for path in sorted((tmp_path / "pdfs").glob("*.pdf")):
        document = ingest_document(db, filename=path.name, content=path.read_bytes(),
                                   is_synthetic=True, data_source="synthetic:seed_v1")
        indexing_service.index_document(db, document.id)


def lost_circulation_well(db) -> str:
    return db.scalars(select(Incident).where(Incident.incident_type == "Lost Circulation")).first().well.well_code


def use_fake_llm(monkeypatch, text):
    def fake(system_prompt, user_prompt, client=None):
        return Generation(text=text, model="fake-llm", latency_ms=1.0)
    monkeypatch.setattr(generator, "generate", fake)


def upload_and_index(client, db, tmp_path):
    """Upload one synthetic report through the API and index it. Returns (document json, well code)."""
    well_code = lost_circulation_well(db)
    generate_reports(db, tmp_path / "pdfs")
    name = f"{well_code}_report.pdf"
    files = {"file": (name, (tmp_path / "pdfs" / name).read_bytes(), "application/pdf")}
    document = client.post("/documents/upload", files=files,
                           data={"is_synthetic": "true", "data_source": "synthetic:seed_v1"}).json()
    assert document["status"] == "extracted"
    assert client.post(f"/documents/{document['id']}/index").json()["status"] == "indexed"
    return document, well_code


# ---------- generator (mocked Ollama) ----------
def test_generator_parses_ollama_reply():
    def handler(request):
        body = json.loads(request.content)
        assert body["stream"] is False and body["model"] == settings.ollama_model
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "  Answer [1]  "}})

    result = generator.generate("system", "user", client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert result.text == "Answer [1]"


def test_generator_reports_unreachable_ollama():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMUnavailableError, match="Ollama"):
        generator.generate("s", "u", client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_generator_reports_missing_model():
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404, json={})))
    with pytest.raises(LLMUnavailableError, match="ollama pull"):
        generator.generate("s", "u", client=client)


# ---------- validator ----------
def test_validator_accepts_grounded_answer():
    result = validate_answer("Lost circulation occurred in NW-001 at 700 m [1].", 1, EVIDENCE)
    assert result.warnings == [] and result.cited == [1]


def test_validator_removes_citations_that_do_not_exist():
    result = validate_answer("A [1] and B [7].", 2, EVIDENCE)
    assert "[7]" not in result.answer and "[1]" in result.answer
    assert result.cited == [1]
    assert any("do not match" in w for w in result.warnings)


def test_validator_warns_when_there_are_no_citations():
    result = validate_answer("Something happened.", 1, EVIDENCE)
    assert result.cited == []
    assert any("no citation" in w for w in result.warnings)


def test_validator_flags_unknown_well_and_depth():
    result = validate_answer("NW-099 lost circulation at 1,234 m [1].", 1, EVIDENCE)
    assert any("NW-099" in w for w in result.warnings)
    assert any("1234" in w for w in result.warnings)


# ---------- context ----------
def test_context_numbers_evidence_and_formats_depth(db, indexed):
    results = retrieve(db, QUESTION, well_code=lost_circulation_well(db))
    context = build_context(results)
    assert context.text.startswith("[1] Document: ")
    assert "SYNTHETIC DATA" in context.text and "m MD" in context.text
    assert 1 <= len(context.used) <= len(results)


# ---------- chat service ----------
def test_grounded_answer_keeps_citations_and_saves_history(db, indexed, monkeypatch):
    well_code = lost_circulation_well(db)
    use_fake_llm(monkeypatch, "Fluid losses were reported [1].")
    result = chat_service.answer_question(db, QUESTION, well_code=well_code)

    assert result["answer_type"] == "generated"
    assert result["warnings"] == []
    first = result["sources"][0]
    assert first["number"] == 1 and first["cited"] is True
    assert first["document_name"].startswith(well_code) and first["page_number"] == 3
    assert all(s["cited"] is False for s in result["sources"][1:])
    assert result["contains_synthetic_data"] is True
    assert db.scalars(select(QueryHistory)).one().question == QUESTION


def test_invalid_citation_is_removed_and_reported(db, indexed, monkeypatch):
    use_fake_llm(monkeypatch, "Losses occurred [1] and also [99].")
    result = chat_service.answer_question(db, QUESTION, well_code=lost_circulation_well(db))
    assert "[99]" not in result["answer"]
    assert any("do not match" in w for w in result["warnings"])


def test_no_relevant_evidence_skips_the_llm(db, indexed, monkeypatch):
    monkeypatch.setattr(settings, "rag_min_score", 0.99)   # vector floor so high that nothing passes

    def must_not_run(system_prompt, user_prompt, client=None):
        raise AssertionError("The LLM must not be called without evidence")

    monkeypatch.setattr(generator, "generate", must_not_run)
    result = chat_service.answer_question(db, "zzzzqq xxyyww")   # no keyword matches either
    assert result["answer_type"] == "insufficient_evidence"
    assert result["answer"] == INSUFFICIENT_MESSAGE and result["sources"] == []


def test_llm_can_report_insufficient_evidence(db, indexed, monkeypatch):
    use_fake_llm(monkeypatch, "INSUFFICIENT_EVIDENCE")
    result = chat_service.answer_question(db, QUESTION)
    assert result["answer_type"] == "insufficient_evidence"
    assert result["answer"] == INSUFFICIENT_MESSAGE
    assert result["sources"] and all(s["cited"] is False for s in result["sources"])


# ---------- API ----------
def test_api_index_ask_history_delete(client, db, raw_dir, tmp_path, monkeypatch):
    document, well_code = upload_and_index(client, db, tmp_path)
    assert client.get("/chat/index-stats").json()["vectors"] == document["chunk_count"]

    use_fake_llm(monkeypatch, "Fluid losses were reported [1].")
    response = client.post("/chat/ask", json={"question": QUESTION, "well_code": well_code})
    body = response.json()
    assert response.status_code == 200 and body["answer_type"] == "generated"
    assert body["sources"][0]["cited"] is True and body["disclaimer"]

    history = client.get("/chat/history").json()
    assert len(history) == 1 and history[0]["question"] == QUESTION

    assert client.delete(f"/documents/{document['id']}").status_code == 204
    assert client.get("/chat/index-stats").json()["vectors"] == 0


def test_api_returns_503_when_llm_is_down(client, db, raw_dir, tmp_path, monkeypatch):
    upload_and_index(client, db, tmp_path)

    def broken(system_prompt, user_prompt, client=None):
        raise LLMUnavailableError("The local language model is not reachable.")

    monkeypatch.setattr(generator, "generate", broken)
    assert client.post("/chat/ask", json={"question": QUESTION}).status_code == 503


def test_api_retrieve_returns_evidence_without_llm(client, db, raw_dir, tmp_path):
    _, well_code = upload_and_index(client, db, tmp_path)
    response = client.post("/chat/retrieve", json={"question": QUESTION, "well_code": well_code})
    assert response.status_code == 200
    body = response.json()
    assert body["sources"] and body["sources"][0]["page_number"] == 3


def test_api_rejects_too_short_question(client):
    assert client.post("/chat/ask", json={"question": "ab"}).status_code == 422