"""Keyword search (BM25) over the indexed chunks, kept in memory.

BM25 scores a chunk higher when it contains the query's words (rare words count more) and does
not let long chunks win just by being long. It is exact-match search, which complements the
embedding search: it finds codes such as NW-001 and rare technical words.
"""
import math
import re
import threading
from dataclasses import dataclass
from typing import Callable, Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.database.models import Document, DocumentChunk

K1 = 1.5   # how quickly repeating a word stops adding score
B = 0.75   # how strongly long chunks are penalised

STOPWORDS = frozenset("""
a an and are as at be been by can could did do does for from had has have how i if in into is it its of on
or that the their there these this those to was were what when where which who whom why will with would about
all also any than then them they we you your me my our please tell give show list between within during while
after before over under per
""".split())

# Words that belong to how a question is phrased, not to what it asks about. Used only when checking
# which question words are missing from the documents (a heuristic: extend it when you see false alarms).
GENERIC_QUESTION_WORDS = frozenset("""
well wells
problem problems issue issues challenge challenges trouble troubles historical history previous previously past
experience experienced experiences encounter encountered encountering report reported reports recorded record
records occur occurred occurs happen happened happens describe describes summarize summarise summary overview
compare comparison compared difference differences nearby near offset proposed radius km kilometre kilometres
kilometer kilometers mile miles m metre metres meter meters ft foot feet md tvd one two three four five six seven
eight nine ten many much most some several each every other another used use uses using cause caused causes
causing observed noted mention mentioned mentions value values amount amounts type types kind kinds
""".split())

_TOKEN_RE = re.compile(r"[a-z]{1,4}-\d{2,4}|[a-z0-9]+")  # keeps well codes like nw-001 in one piece


def stem(token: str) -> str:
    """Very small plural remover: losses -> loss, wells -> well, formations -> formation."""
    if any(ch.isdigit() for ch in token) or len(token) <= 3:
        return token
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        if drop_stopwords and raw in STOPWORDS:
            continue
        tokens.append(stem(raw))
    return tokens


@dataclass(frozen=True)
class ChunkMeta:
    chunk_id: int
    document_id: int
    well_code: Optional[str]
    formation_name: Optional[str]
    incident_type: Optional[str]
    depth_start: Optional[float]
    depth_end: Optional[float]


class BM25Index:
    def __init__(self, entries: list[tuple[ChunkMeta, str]]):
        self.metas = [meta for meta, _ in entries]
        self.by_id = {meta.chunk_id: meta for meta in self.metas}
        self.size = len(entries)
        self.postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(position, term frequency)]
        self.lengths: list[int] = []
        for position, (_, text) in enumerate(entries):
            tokens = tokenize(text)
            self.lengths.append(len(tokens))
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            for term, frequency in counts.items():
                self.postings.setdefault(term, []).append((position, frequency))
        self.avg_length = (sum(self.lengths) / self.size) if self.size else 0.0
        self.formation_names = sorted({m.formation_name for m in self.metas if m.formation_name})
        self.well_codes = {m.well_code for m in self.metas if m.well_code}

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    def search(self, query_tokens: list[str], limit: int,
               accept: Optional[Callable[[ChunkMeta], bool]] = None) -> list[tuple[int, float]]:
        """Best chunks as (chunk_id, bm25_score), best first. Only chunks passing `accept` are scored."""
        if not self.size:
            return []
        average = self.avg_length or 1.0
        scores: dict[int, float] = {}
        for term in set(query_tokens):
            postings = self.postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (self.size - df + 0.5) / (df + 0.5))  # rare word = big weight
            for position, frequency in postings:
                if accept is not None and not accept(self.metas[position]):
                    continue
                norm = frequency + K1 * (1 - B + B * self.lengths[position] / average)
                scores[position] = scores.get(position, 0.0) + idf * frequency * (K1 + 1) / norm
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
        return [(self.metas[position].chunk_id, score) for position, score in ranked]

    def unmatched_terms(self, question: str) -> list[str]:
        """Question words that appear in NO indexed chunk (heuristic, see GENERIC_QUESTION_WORDS)."""
        missing: list[str] = []
        for raw in _TOKEN_RE.findall(question.lower()):
            if raw in STOPWORDS or raw in GENERIC_QUESTION_WORDS or any(ch.isdigit() for ch in raw):
                continue
            if self.document_frequency(stem(raw)) == 0 and raw not in missing:
                missing.append(raw)
        return missing


# ---- one shared index, rebuilt automatically when the set of indexed chunks changes ----
_lock = threading.Lock()
_cache: dict = {"signature": None, "index": None}


def reset_cache() -> None:
    with _lock:
        _cache["signature"] = None
        _cache["index"] = None


def _signature(db: Session) -> tuple:
    row = db.execute(
        select(func.count(DocumentChunk.id), func.coalesce(func.sum(DocumentChunk.id), 0),
               func.max(DocumentChunk.created_at))
        .select_from(DocumentChunk)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == "indexed")
    ).one()
    return tuple(row)


def _build(db: Session) -> BM25Index:
    rows = db.execute(
        select(DocumentChunk.id, DocumentChunk.document_id, DocumentChunk.well_code,
               DocumentChunk.formation_name, DocumentChunk.incident_type, DocumentChunk.depth_start,
               DocumentChunk.depth_end, DocumentChunk.content, Document.original_filename)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.status == "indexed")
        .order_by(DocumentChunk.id)
    ).all()
    entries = []
    for (chunk_id, document_id, well_code, formation, incident, start, end, content, filename) in rows:
        meta = ChunkMeta(chunk_id, document_id, well_code, formation, incident, start, end)
        # The extracted metadata is searchable too: a chunk about "fluid losses" is also found by "lost circulation".
        text = f"{content} {well_code or ''} {formation or ''} {incident or ''} {filename}"
        entries.append((meta, text))
    return BM25Index(entries)


def get_index(db: Session) -> BM25Index:
    signature = _signature(db)
    with _lock:
        if _cache["index"] is None or _cache["signature"] != signature:
            _cache["index"] = _build(db)
            _cache["signature"] = signature
        return _cache["index"]