import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.core.config import Settings
from app.main import create_app
from app.services import embeddings


def _settings(**overrides) -> Settings:
    values = {
        "GROQ_API_KEY": "test-groq",
        "TAVILY_API_KEY": "test-tavily",
        "PINECONE_API_KEY": "test-pinecone",
        "APP_ENV": "test",
    }
    values.update(overrides)
    return Settings(**values)


def test_warm_up_embeddings_loads_model_and_runs_inference(monkeypatch):
    queries = []

    class FakeEmbeddings:
        def embed_query(self, text: str):
            queries.append(text)
            return [0.1, 0.2, 0.3]

    monkeypatch.setattr(embeddings, "get_embeddings", lambda: FakeEmbeddings())

    embeddings.warm_up_embeddings()

    assert len(queries) == 1
    assert "warm-up" in queries[0]


def test_lifespan_warms_embeddings_before_serving_requests(monkeypatch):
    calls = []
    monkeypatch.setattr(
        main_module,
        "warm_up_embeddings",
        lambda: calls.append("warmed"),
    )
    app = create_app(settings=_settings())

    with TestClient(app) as client:
        assert calls == ["warmed"]
        response = client.get("/")
        assert response.status_code == 200

    assert calls == ["warmed"]


def test_lifespan_skips_warmup_when_required_keys_are_missing(monkeypatch):
    calls = []
    monkeypatch.setattr(
        main_module,
        "warm_up_embeddings",
        lambda: calls.append("warmed"),
    )
    settings = _settings(
        GROQ_API_KEY="",
        TAVILY_API_KEY="",
        PINECONE_API_KEY="",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200

    assert calls == []


def test_lifespan_aborts_startup_when_warmup_fails(monkeypatch):
    def fail_warmup():
        raise RuntimeError("embedding model unavailable")

    monkeypatch.setattr(main_module, "warm_up_embeddings", fail_warmup)
    app = create_app(settings=_settings())

    with pytest.raises(RuntimeError, match="embedding model unavailable"):
        with TestClient(app):
            pass
