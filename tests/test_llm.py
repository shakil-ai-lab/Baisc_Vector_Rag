import pytest
import requests

from basic_rag.config import Settings, load_settings
from basic_rag.llm import (
    LLMError,
    LLMUnavailableError,
    OllamaProvider,
    OpenAICompatibleProvider,
    create_provider,
)

MESSAGES = [{"role": "user", "content": "hi"}]


class FakeResponse:
    def __init__(self, status_code=200, payload=None, text=""):
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.last_post = None

    def post(self, url, json=None, timeout=None, headers=None):
        self.last_post = {"url": url, "json": json, "headers": headers}
        if self.error:
            raise self.error
        return self.response

    def get(self, url, timeout=None):
        if self.error:
            raise self.error
        return self.response


def test_ollama_returns_answer_and_sends_expected_request():
    session = FakeSession(FakeResponse(payload={"message": {"content": " Hello there. "}}))
    provider = OllamaProvider("http://localhost:11434/", "llama3.2", session=session)
    assert provider.generate(MESSAGES) == "Hello there."
    sent = session.last_post
    assert sent["url"] == "http://localhost:11434/api/chat"
    assert sent["json"]["model"] == "llama3.2"
    assert sent["json"]["stream"] is False
    assert sent["json"]["messages"] == MESSAGES


def test_ollama_not_running_gives_setup_message_instead_of_crashing():
    session = FakeSession(error=requests.exceptions.ConnectionError("refused"))
    provider = OllamaProvider("http://localhost:11434", "llama3.2", session=session)
    with pytest.raises(LLMUnavailableError) as info:
        provider.generate(MESSAGES)
    assert "ollama pull llama3.2" in str(info.value)
    ready, message = provider.check_status()
    assert ready is False and "ollama.com" in message


def test_ollama_missing_model():
    session = FakeSession(FakeResponse(status_code=404, text="model not found"))
    provider = OllamaProvider("http://x", "nomodel", session=session)
    with pytest.raises(LLMUnavailableError, match="ollama pull nomodel"):
        provider.generate(MESSAGES)


def test_ollama_bad_responses_raise_llm_error():
    for response in (
        FakeResponse(status_code=500, text="boom"),
        FakeResponse(payload={"unexpected": 1}),
        FakeResponse(payload={"message": {"content": "   "}}),
    ):
        provider = OllamaProvider("http://x", "m", session=FakeSession(response))
        with pytest.raises(LLMError):
            provider.generate(MESSAGES)


def test_ollama_check_status_detects_downloaded_model():
    payload = {"models": [{"name": "llama3.2:latest"}]}
    provider = OllamaProvider("http://x", "llama3.2", session=FakeSession(FakeResponse(payload=payload)))
    assert provider.check_status()[0] is True
    other = OllamaProvider("http://x", "mistral", session=FakeSession(FakeResponse(payload=payload)))
    ready, message = other.check_status()
    assert ready is False and "ollama pull mistral" in message


def test_openai_compatible_sends_key_only_in_header():
    session = FakeSession(FakeResponse(payload={"choices": [{"message": {"content": "Answer"}}]}))
    provider = OpenAICompatibleProvider("https://api.example.com/v1/", "m1", api_key="secret", session=session)
    assert provider.generate(MESSAGES) == "Answer"
    assert session.last_post["url"] == "https://api.example.com/v1/chat/completions"
    assert session.last_post["headers"]["Authorization"] == "Bearer secret"
    assert "secret" not in str(session.last_post["json"])


def test_openai_compatible_requires_model():
    with pytest.raises(LLMError):
        OpenAICompatibleProvider("https://api.example.com/v1", "")


def test_create_provider_selects_by_setting():
    settings = load_settings()
    assert isinstance(create_provider(settings), OllamaProvider)
    from dataclasses import replace

    with pytest.raises(LLMError, match="Unknown LLM provider"):
        create_provider(replace(settings, llm_provider="nope"))
    compat = create_provider(replace(settings, llm_provider="openai_compatible", llm_model="m"))
    assert isinstance(compat, OpenAICompatibleProvider)
