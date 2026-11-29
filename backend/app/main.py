"""Entry point of the FastAPI application."""
import logging
import threading
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import auth, chat, comparison, dashboard, documents, intelligence, reports, wells
from app.api.deps import require_login
from app.config import settings
from app.ingestion import embedding

logger = logging.getLogger(__name__)


def _warm_up() -> None:
    """Load the embedding model now, so the first question does not pay for it."""
    try:
        embedding.get_embedder().embed_query("warm up")
    except Exception:
        logger.warning("Embedding warm-up failed; the model will load on the first question.", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.warmup_on_startup:
        threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(
    title=f"{settings.app_name} API",
    version=settings.app_version,
    description="Nearby Wells Intelligence System: offset well knowledge and decision support.",
    lifespan=lifespan,
)

# CORS: lets the React frontend (a different port) call this backend.
origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

protect = [Depends(require_login)]
app.include_router(auth.router)
app.include_router(dashboard.router)
app.include_router(reports.router)
app.include_router(comparison.router, dependencies=protect)
app.include_router(wells.router, dependencies=protect)
app.include_router(documents.router, dependencies=protect)
app.include_router(chat.router, dependencies=protect)
app.include_router(intelligence.router, dependencies=protect)


@app.get("/health")
def health():
    """Basic check that the backend is running."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
    }


@app.get("/health/ollama")
def health_ollama():
    """Check that Ollama is reachable and the configured model is installed."""
    try:
        response = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        response.raise_for_status()
        installed = [m["name"] for m in response.json().get("models", [])]
        return {
            "ollama_reachable": True,
            "configured_model": settings.ollama_model,
            "model_installed": settings.ollama_model in installed,
            "installed_models": installed,
        }
    except httpx.HTTPError:
        return {
            "ollama_reachable": False,
            "configured_model": settings.ollama_model,
            "model_installed": False,
            "installed_models": [],
        }