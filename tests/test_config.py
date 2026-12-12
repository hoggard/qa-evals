from qa_evals.config import load_settings


def test_ollama_settings(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3.5:4b")
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "none")
    settings = load_settings("ollama")
    assert settings.base_url == "http://localhost:11434/v1"
    assert settings.model == "qwen3.5:4b"
    assert settings.api_key == ""
    assert settings.reasoning_effort == "none"
    assert settings.timeout_s >= 300


def test_ollama_default_base_url(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    settings = load_settings("ollama")
    assert settings.base_url == "http://localhost:11434/v1"


def test_openai_settings(monkeypatch):
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    settings = load_settings("openai")
    assert settings.model == "gpt-4o-mini"
    assert settings.reasoning_effort is None
