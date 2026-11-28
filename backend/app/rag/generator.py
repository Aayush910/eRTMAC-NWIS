"""Ask the local LLM (through Ollama) to write the answer."""
import time
from dataclasses import dataclass
from typing import Optional

import httpx

from app.config import settings
from app.core.exceptions import LLMUnavailableError


@dataclass
class Generation:
    text: str
    model: str
    latency_ms: float


def generate(system_prompt: str, user_prompt: str, client: Optional[httpx.Client] = None) -> Generation:
    payload = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "options": {"temperature": settings.llm_temperature, "num_ctx": settings.llm_num_ctx},
    }
    url = f"{settings.ollama_base_url}/api/chat"
    started = time.perf_counter()
    try:
        if client is not None:
            response = client.post(url, json=payload)
        else:
            with httpx.Client(timeout=settings.llm_timeout_seconds) as http:
                response = http.post(url, json=payload)
    except httpx.TimeoutException as exc:
        raise LLMUnavailableError("The local language model took too long to answer.") from exc
    except httpx.HTTPError as exc:
        raise LLMUnavailableError(
            "The local language model is not reachable. Make sure Ollama is running.") from exc

    if response.status_code == 404:
        raise LLMUnavailableError(
            f"The model '{settings.ollama_model}' is not installed. Run: ollama pull {settings.ollama_model}")
    if response.status_code >= 400:
        raise LLMUnavailableError("The local language model returned an error.")

    text = ((response.json().get("message") or {}).get("content") or "").strip()
    if not text:
        raise LLMUnavailableError("The local language model returned an empty answer.")
    return Generation(text=text, model=settings.ollama_model,
                      latency_ms=round((time.perf_counter() - started) * 1000, 1))