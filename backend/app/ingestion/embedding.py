"""Local embedding model (Sentence Transformers).

IMPORTANT: documents and questions must be embedded by the SAME model. The vector
index remembers which model built it and refuses to mix models (see vector_store).
"""
import logging
import threading
from functools import lru_cache

from app.config import settings

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 32, query_prefix: str = ""):
        self.model_name = model_name
        self.device_setting = device
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self._model = None
        self._lock = threading.RLock()

    def _load(self):
        """Load the model on first use (takes a few seconds; downloads it the very first time)."""
        with self._lock:
            if self._model is None:
                import torch  # imported here so the tests never need it
                from sentence_transformers import SentenceTransformer

                device = self.device_setting
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Loading embedding model %s on %s", self.model_name, device)
                self._model = SentenceTransformer(self.model_name, device=device)
            return self._model

    @property
    def device_name(self) -> str:
        return str(self._load().device)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        with self._lock:
            vectors = model.encode(
                texts, batch_size=self.batch_size, normalize_embeddings=True,
                convert_to_numpy=True, show_progress_bar=False,
            )
        return vectors.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        # bge models are trained to see a short instruction in front of questions (not passages).
        return self._encode([self.query_prefix + text])[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder(
        settings.embedding_model, settings.embedding_device,
        settings.embedding_batch_size, settings.embedding_query_prefix,
    )


def build_embedding_text(chunk, document_name: str) -> str:
    """The text we embed: a small context header plus the chunk. The stored text is unchanged.
    The header lets a question about NW-001 find a chunk that never repeats the well code."""
    parts = [f"Document: {document_name}"]
    if chunk.well_code:
        parts.append(f"Well: {chunk.well_code}")
    if chunk.section_label:
        parts.append(chunk.section_label)
    return f"{' | '.join(parts)}\n{chunk.content}"