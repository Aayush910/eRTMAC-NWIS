from app.database.models import Document
from app.rag import keyword_index
from app.rag.keyword_index import BM25Index, ChunkMeta, stem, tokenize
from app.services import document_services as document_service


def meta(chunk_id, well="NW-001", incident=None, formation=None, start=None, end=None, document_id=1):
    return ChunkMeta(chunk_id, document_id, well, formation, incident, start, end)


def small_index():
    return BM25Index([
        (meta(1, well="NW-001"), "A kick was detected at 900 m MD in the Harbor Sandstone."),
        (meta(2, well="NW-002"), "Lost circulation occurred and fluid losses were recorded."),
        (meta(3, well="NW-002"), "Mud pump failure caused a delay while the pump was repaired."),
    ])


def test_tokenizer_keeps_well_codes_and_removes_plurals():
    assert tokenize("Drilling fluid losses in NW-001") == ["drilling", "fluid", "loss", "nw-001"]
    assert stem("formations") == "formation" and stem("status") == "status" and stem("losses") == "loss"


def test_rare_word_ranks_the_right_chunk_first():
    index = small_index()
    assert index.search(tokenize("kick"), 3)[0][0] == 1
    assert index.search(tokenize("fluid losses"), 3)[0][0] == 2


def test_search_filter_excludes_chunks():
    index = small_index()
    hits = index.search(tokenize("pump failure kick"), 5, accept=lambda m: m.well_code == "NW-001")
    assert [chunk_id for chunk_id, _ in hits] == [1]


def test_unmatched_terms_ignore_question_wording_and_well_codes():
    index = small_index()
    assert index.unmatched_terms("What was the mud weight in NW-001?") == ["weight"]
    assert index.unmatched_terms("Which wells had a kick at 900 m?") == []


def test_index_rebuilds_when_documents_change(db, indexed_reports):
    first = keyword_index.get_index(db)
    assert first.size > 0
    assert keyword_index.get_index(db) is first          # unchanged data: same object, no rebuild

    document = db.get(Document, indexed_reports[0].id)
    removed = document.chunk_count
    assert document_service.delete_document(db, document.id)
    second = keyword_index.get_index(db)
    assert second is not first and second.size == first.size - removed