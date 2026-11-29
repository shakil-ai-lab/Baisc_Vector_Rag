"""LLM providers. Default: Ollama (local, free). Another provider can be selected in settings."""

from __future__ import annotations

from typing import Any, Protocol

import requests

from basic_rag.config import Settings


class LLMError(RuntimeError):
    """The LLM could not produce an answer."""


class LLMUnavailableError(LLMError):
    """The LLM server cannot be reached or the model is missing. The message explains the setup."""


class LLMProvider(Protocol):
    """Anything that can answer a list of chat messages."""

    def generate(self, messages: list[dict[str, str]]) -> str: ...


def ollama_setup_help(base_url: str, model: str) -> str:
    """Setup instructions shown when Ollama is not ready."""
    return (
        f"Ollama is not reachable at {base_url}.\n"
        "1. Install Ollama from https://ollama.com/download\n"
        "2. Start it:        ollama serve   (the desktop app starts it automatically)\n"
        f"3. Download model:  ollama pull {model}\n"
        "Then ask your question again."
    )


class OllamaProvider:
    """Talks to a local Ollama server through its REST API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        temperature: float = 0.1,
        timeout: float = 180.0,
        session: Any | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self._http = session if session is not None else requests

    def check_status(self) -> tuple[bool, str]:
        """Return ``(ready, message)``: is the server up and is the model downloaded?"""
        try:
            response = self._http.get(f"{self.base_url}/api/tags", timeout=5)
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            return False, ollama_setup_help(self.base_url, self.model)
        if response.status_code != 200:
            return False, f"Ollama answered with HTTP {response.status_code}."
        try:
            installed = {item["name"] for item in response.json().get("models", [])}
        except (ValueError, KeyError, AttributeError):
            return False, "Ollama returned an unexpected response."
        wanted = self.model if ":" in self.model else f"{self.model}:latest"
        if wanted not in installed:
            return False, f"Model '{self.model}' is not downloaded. Run: ollama pull {self.model}"
        return True, f"Ollama is ready (model: {self.model})."

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Send the chat messages to Ollama and return the answer text."""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        try:
            response = self._http.post(
                f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
            )
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            raise LLMUnavailableError(ollama_setup_help(self.base_url, self.model)) from exc

        if response.status_code == 404:
            raise LLMUnavailableError(
                f"Model '{self.model}' was not found in Ollama. Run: ollama pull {self.model}"
            )
        if response.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            content = response.json()["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("Ollama returned a response in an unexpected format.") from exc
        if not content or not content.strip():
            raise LLMError("Ollama returned an empty answer.")
        return content.strip()


class OpenAICompatibleProvider:
    """Any server that implements the OpenAI ``/chat/completions`` API.

    The API key is read from the ``LLM_API_KEY`` environment variable (see
    ``.env.example``). It is never written in the source code.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float = 0.1,
        timeout: float = 180.0,
        session: Any | None = None,
    ) -> None:
        if not model:
            raise LLMError("LLM_MODEL is not set. Set it in .env to use this provider.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self._http = session if session is not None else requests

    def generate(self, messages: list[dict[str, str]]) -> str:
        """Send the chat messages and return the answer text."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        try:
            response = self._http.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            raise LLMUnavailableError(f"Cannot reach the LLM server at {self.base_url}.") from exc
        if response.status_code != 200:
            raise LLMError(f"LLM server returned HTTP {response.status_code}: {response.text[:200]}")
        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("The LLM server returned a response in an unexpected format.") from exc
        if not content or not content.strip():
            raise LLMError("The LLM server returned an empty answer.")
        return content.strip()


def create_provider(settings: Settings) -> LLMProvider:
    """Create the LLM provider selected in the settings."""
    if settings.llm_provider == "ollama":
        return OllamaProvider(
            settings.ollama_url,
            settings.ollama_model,
            temperature=settings.temperature,
            timeout=settings.llm_timeout,
        )
    if settings.llm_provider == "openai_compatible":
        return OpenAICompatibleProvider(
            settings.llm_base_url,
            settings.llm_model,
            api_key=settings.llm_api_key,
            temperature=settings.temperature,
            timeout=settings.llm_timeout,
        )
    raise LLMError(
        f"Unknown LLM provider '{settings.llm_provider}'. Use 'ollama' or 'openai_compatible'."
    )
