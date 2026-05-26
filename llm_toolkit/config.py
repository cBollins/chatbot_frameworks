import os
from dotenv import load_dotenv
import httpx

# --- API  ---
_openrouter_api_key: str | None = None
_api_url: str = "https://openrouter.ai/api/v1"

# --- Model ---
_model: str | None = None

def set_openrouter_api_key(key: str):
    global _openrouter_api_key
    _openrouter_api_key = key

def get_openrouter_api_key() -> str | None:
    load_dotenv()
    return _openrouter_api_key or os.getenv("OPENROUTER_API_KEY")


def get_api_url() -> str:
    return _api_url

def set_model(model: str) -> None:
    global _model
    _model = model

def get_model() -> str:
    if not _model:
        raise ValueError("No model specified, call set_model() first.")
    return _model


def validate() -> None:
    load_dotenv()
    if not get_openrouter_api_key():
        raise EnvironmentError("OPENROUTER_API_KEY not set.")
    if not _model:
        raise ValueError("Model not set. Call set_model() first.")


def suggest_models(filter: str | None = None) -> list[str]:
    api_key = get_openrouter_api_key()
    if not api_key:
        raise EnvironmentError("OPENROUTER_API_KEY not set.")

    response = httpx.get(
        "https://openrouter.ai/api/v1/models",
        headers={"Authorization": f"Bearer {api_key}"}
    )
    response.raise_for_status()
    models = response.json()["data"]
    ids = [m["id"] for m in models]
    if filter:
        ids = [m for m in ids if filter.lower() in m.lower()]
    return ids