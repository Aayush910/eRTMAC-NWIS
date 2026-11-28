"""Entry point of the FastAPI application."""
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import chat, documents, wells
from app.config import settings

app = FastAPI(
    title=f"{settings.app_name} API",
    version=settings.app_version,
    description="Nearby Wells Intelligence System: offset well knowledge and decision support.",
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

app.include_router(wells.router)
app.include_router(documents.router)
app.include_router(chat.router)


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