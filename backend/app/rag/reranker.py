"""Cross-encoder reranker.

The embedding model (bi-encoder) turns the question and each passage into vectors SEPARATELY and compares them:
fast, but approximate. A cross-encoder reads the question and one passage TOGETHER and scores how well the passage
answers it: more accurate, but slower, so we only use it on the best few candidates.
"""
import logging
import threading
from functools import lru_cache

from app.config import settings

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device_setting = device
        self._model = None
        self._lock = threading.RLock()

    def _load(self):
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import CrossEncoder

                device = self.device_setting
                if device == "auto":
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info("Loading reranker %s on %s", self.model_name, device)
                self._model = CrossEncoder(self.model_name, device=device)
            return self._model

    def score(self, query: str, passages: list[str]) -> list[float]:
        """One relevance score per passage (higher = more relevant). The scale depends on the model."""
        if not passages:
            return []
        model = self._load()
        with self._lock:
            scores = model.predict([(query, p) for p in passages], batch_size=16, show_progress_bar=False)
        return [float(s) for s in scores]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    return Reranker(settings.rerank_model, settings.embedding_device)