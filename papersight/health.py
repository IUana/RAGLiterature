from __future__ import annotations

from typing import Iterable

import requests

from papersight.config import AppConfig


def _model_exists(requested_model: str, installed_models: Iterable[str]) -> bool:
    req = requested_model.strip().lower()
    installed = {m.strip().lower() for m in installed_models if m}
    if req in installed:
        return True
    if ":" not in req and f"{req}:latest" in installed:
        return True
    return False


def check_ollama_health(config: AppConfig) -> dict:
    tags_url = f"{config.ollama_base_url.rstrip('/')}/api/tags"
    try:
        response = requests.get(tags_url, timeout=5)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        return {
            "ok": False,
            "server_ok": False,
            "installed_models": [],
            "missing_models": [config.ollama_llm_model, config.ollama_embed_model],
            "message": f"Ollama is unreachable: {exc}",
        }

    installed_models = [item.get("name", "") for item in payload.get("models", [])]
    missing = []
    if not _model_exists(config.ollama_llm_model, installed_models):
        missing.append(config.ollama_llm_model)
    if not _model_exists(config.ollama_embed_model, installed_models):
        missing.append(config.ollama_embed_model)

    if missing:
        return {
            "ok": False,
            "server_ok": True,
            "installed_models": installed_models,
            "missing_models": missing,
            "message": (
                "Ollama is online but required models are missing. "
                f"Please pull: {', '.join(missing)}"
            ),
        }

    return {
        "ok": True,
        "server_ok": True,
        "installed_models": installed_models,
        "missing_models": [],
        "message": "Ollama and required models are ready.",
    }
