from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import time
from typing import Any

import requests

from hrag.config import DATA_DIR

SETTINGS_PATH = DATA_DIR / "model_settings.json"

PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "Local Grounded (No API)": {
        "provider": "local",
        "base_url": "",
        "default_model": "local-grounded-synthesizer",
    },
    "OpenAI": {
        "provider": "openai_compat",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-4o-mini",
    },
    "Google Gemini": {
        "provider": "openai_compat",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-2.5-flash",
    },
    "Anthropic": {
        "provider": "anthropic",
        "base_url": "https://api.anthropic.com/v1",
        "default_model": "claude-3-5-haiku-latest",
    },
    "Groq": {
        "provider": "openai_compat",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
    },
    "OpenRouter": {
        "provider": "openai_compat",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4o-mini",
    },
    "Ollama (Local Server)": {
        "provider": "openai_compat",
        "base_url": "http://localhost:11434/v1",
        "default_model": "llama3.2",
    },
    "Custom OpenAI-Compatible": {
        "provider": "openai_compat",
        "base_url": "http://localhost:8000/v1",
        "default_model": "custom-model",
    },
}


@dataclass
class ModelProfile:
    id: str
    name: str
    provider: str  # "local", "openai_compat", "anthropic"
    base_url: str
    model_name: str
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 700


def _default_settings() -> dict[str, Any]:
    profiles = [
        ModelProfile(
            id="local-default",
            name="Local Grounded Synthesizer (Offline)",
            provider="local",
            base_url="",
            model_name="local-grounded-synthesizer",
            api_key="",
            temperature=0.0,
            max_tokens=700,
        )
    ]
    return {
        "active_model_id": "local-default",
        "query_optimization_mode": "synonym_expansion",
        "profiles": [asdict(p) for p in profiles],
    }


def load_model_settings() -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not SETTINGS_PATH.exists():
        data = _default_settings()
        save_model_settings(data)
        return data
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if "profiles" not in data or not data["profiles"]:
            return _default_settings()
        return data
    except Exception:
        return _default_settings()


def save_model_settings(settings: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def get_active_profile(settings: dict[str, Any] | None = None) -> ModelProfile:
    cfg = settings or load_model_settings()
    active_id = cfg.get("active_model_id", "local-default")
    for raw in cfg.get("profiles", []):
        if raw.get("id") == active_id:
            return ModelProfile(**raw)
    first = cfg.get("profiles", [])[0]
    return ModelProfile(**first)


def call_llm_api(prompt: str, profile: ModelProfile, timeout: int = 25) -> tuple[bool, str]:
    """
    Call an external/local LLM API using the configured ModelProfile.
    Returns (success, response_text_or_error).
    """
    if profile.provider == "local":
        return False, "Local mode does not invoke an external API."

    api_key = profile.api_key.strip() or os.environ.get("OPENAI_API_KEY", "")
    base_url = profile.base_url.rstrip("/")

    if profile.provider == "anthropic":
        if not api_key:
            return False, "Missing Anthropic API key."
        try:
            resp = requests.post(
                f"{base_url}/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": profile.model_name,
                    "max_tokens": profile.max_tokens,
                    "temperature": profile.temperature,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=timeout,
            )
            if not resp.ok:
                return False, f"HTTP {resp.status_code}: {resp.text[:300]}"
            data = resp.json()
            text = "".join(
                blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"
            ).strip()
            return bool(text), text or "Empty response from Anthropic API."
        except Exception as exc:
            return False, str(exc)

    # OpenAI-compatible (OpenAI, Gemini, Groq, OpenRouter, Ollama, Custom)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers=headers,
            json={
                "model": profile.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": profile.temperature,
                "max_tokens": profile.max_tokens,
            },
            timeout=timeout,
        )
        if not resp.ok:
            return False, f"HTTP {resp.status_code}: {resp.text[:300]}"
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        return True, text
    except Exception as exc:
        return False, str(exc)


def test_model_connection(profile: ModelProfile) -> tuple[bool, str, float]:
    """Ping the configured model endpoint with a tiny prompt and measure latency."""
    t0 = time.perf_counter()
    if profile.provider == "local":
        return True, "Local Grounded Synthesizer is ready (offline, 0 ms API latency).", 0.0
    ok, msg = call_llm_api("Reply with exactly: OK", profile, timeout=15)
    ms = (time.perf_counter() - t0) * 1000
    return ok, msg, ms
