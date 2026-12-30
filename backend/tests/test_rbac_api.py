from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.agent.graph import AgenticRAGService
from app.api.deps import (
    get_agent_service,
    get_app_settings,
    get_ingestion_service,
    get_vectorstore_service,
)
from app.core.config import Settings
from app.main import create_app
from app.schemas.ingest import IngestResponse, KBStatsResponse, NamespaceStats
from tests.conftest import FakeLLM, FakeRetriever, FakeWebSearchService


def _settings() -> Settings:
    return Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
    )


def _docs():
    return [
        Document(
            page_content="Employee handbook content.",
            metadata={"source": "handbook", "title": "Employee Handbook", "access_level": "employee"},
        ),
        Document(
            page_content="Manager playbook content.",
            metadata={"source": "manager-playbook", "title": "Manager Playbook", "access_level": "manager"},
        ),
        Document(
            page_content="Admin secret content.",
            metadata={"source": "admin-secret", "title": "Admin Secret", "access_level": "admin"},
        ),
        Document(
            page_content="Legacy untagged content.",
            metadata={"source": "legacy-doc", "title": "Legacy Doc"},
        ),
    ]


class FakeVectorStoreService:
    def get_stats(self) -> KBStatsResponse:
        return KBStatsResponse(
            index_name="industry-agentic-rag-kb",
            default_namespace="langgraph-agentic-rag",
            dimension=384,
            total_vector_count=17,
            namespaces={
                "langgraph-agentic-rag": NamespaceStats(vector_count=12),
                "other-ns": NamespaceStats(vector_count=5),
            },
        )


class RecordingIngestionService:
    def __init__(self):
        self.calls = []

    def ingest_url(self, url: str, namespace=None, access_level: str = "employee") -> IngestResponse:
        self.calls.append(("url", url, namespace, access_level))
        return IngestResponse(
            index_name="industry-agentic-rag-kb",
            namespace=namespace or "langgraph-agentic-rag",
            source=url,
            documents_loaded=1,
            chunks_indexed=5,
            access_level=access_level,
        )

    def ingest_text(
        self,
        title: str,
        content: str,
        source: str = "manual-upload",
        namespace=None,
        access_level: str = "employee",
    ) -> IngestResponse:
        self.calls.append(("text", title, namespace, access_level))
        return IngestResponse(
            index_name="industry-agentic-rag-kb",
            namespace=namespace or "langgraph-agentic-rag",
            source=source,
            documents_loaded=1,
            chunks_indexed=2,
            access_level=access_level,
        )


def _client(settings=None):
    settings = settings or _settings()
    app = create_app(settings=settings)
    docs = _docs()

    agent_service = AgenticRAGService(
        settings=settings,
        llm=FakeLLM(route="kb", kb_grade="good", answer_text="Grounded answer."),
        retriever_factory=lambda _ns: FakeRetriever(docs=docs),
        web_search_service=FakeWebSearchService(),  # type: ignore[arg-type]
    )
    ingestion_service = RecordingIngestionService()

    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_agent_service] = lambda: agent_service
    app.dependency_overrides[get_vectorstore_service] = lambda: FakeVectorStoreService()
    app.dependency_overrides[get_ingestion_service] = lambda: ingestion_service

    return TestClient(app), ingestion_service


def test_chat_role_filters_documents_by_access_level():
    client, _ = _client()

    employee = client.post("/api/v1/chat", json={"question": "What policies exist?"})
    assert employee.status_code == 200
    assert {c["title"] for c in employee.json()["citations"]} == {
        "Employee Handbook",
    }

    manager = client.post(
        "/api/v1/chat",
        headers={"X-User-Role": "manager"},
        json={"question": "What policies exist?"},
    )
    assert manager.status_code == 200
    assert {c["title"] for c in manager.json()["citations"]} == {
        "Employee Handbook",
        "Manager Playbook",
    }

    admin = client.post(
        "/api/v1/chat",
        headers={"X-User-Role": "admin"},
        json={"question": "What policies exist?"},
    )
    assert admin.status_code == 200
    assert {c["title"] for c in admin.json()["citations"]} == {
        "Employee Handbook",
        "Manager Playbook",
        "Admin Secret",
        "Legacy Doc",
    }


def test_unknown_role_is_rejected():
    client, _ = _client()
    res = client.post(
        "/api/v1/chat",
        headers={"X-User-Role": "superuser"},
        json={"question": "Hello"},
    )
    assert res.status_code == 403
    assert res.json()["code"] == "forbidden"


def test_namespace_override_is_enforced_for_chat_and_stream():
    client, _ = _client()

    denied_chat = client.post(
        "/api/v1/chat",
        headers={"X-User-Role": "employee"},
        json={"question": "Hello", "namespace": "other-ns"},
    )
    assert denied_chat.status_code == 403

    denied_stream = client.post(
        "/api/v1/chat/stream",
        headers={"X-User-Role": "employee"},
        json={"question": "Hello", "namespace": "other-ns"},
    )
    assert denied_stream.status_code == 403

    allowed_admin = client.post(
        "/api/v1/chat",
        headers={"X-User-Role": "admin"},
        json={"question": "Hello", "namespace": "other-ns"},
    )
    assert allowed_admin.status_code == 200

    scoped_manager = client.post(
        "/api/v1/chat",
        headers={
            "X-User-Role": "manager",
            "X-User-Namespaces": "langgraph-agentic-rag,team-a",
        },
        json={"question": "Hello", "namespace": "team-a"},
    )
    assert scoped_manager.status_code == 200


def test_ingest_permissions_and_access_level_limits():
    client, ingestion = _client()

    employee_res = client.post(
        "/api/v1/ingest/text",
        headers={"X-User-Role": "employee"},
        json={
            "title": "Employee note",
            "content": "Employee cannot upload knowledge base documents.",
        },
    )
    assert employee_res.status_code == 403
    assert ingestion.calls == []

    manager_admin_level = client.post(
        "/api/v1/ingest/text",
        headers={"X-User-Role": "manager"},
        json={
            "title": "Admin doc",
            "content": "Managers must not create admin-classified documents.",
            "access_level": "admin",
        },
    )
    assert manager_admin_level.status_code == 403

    manager_ok = client.post(
        "/api/v1/ingest/text",
        headers={
            "X-User-Role": "manager",
            "X-User-Namespaces": "langgraph-agentic-rag,team-a",
        },
        json={
            "title": "Manager doc",
            "content": "Managers may create manager-classified documents.",
            "namespace": "team-a",
            "access_level": "manager",
        },
    )
    assert manager_ok.status_code == 200
    assert manager_ok.json()["access_level"] == "manager"
    assert manager_ok.json()["namespace"] == "team-a"
    assert ingestion.calls[-1] == ("text", "Manager doc", "team-a", "manager")

    manager_wrong_ns = client.post(
        "/api/v1/ingest/text",
        headers={"X-User-Role": "manager"},
        json={
            "title": "Wrong namespace",
            "content": "Managers cannot ingest into a namespace they do not own.",
            "namespace": "other-ns",
        },
    )
    assert manager_wrong_ns.status_code == 403

    admin_ok = client.post(
        "/api/v1/ingest/text",
        headers={"X-User-Role": "admin"},
        json={
            "title": "Admin doc",
            "content": "Admins may ingest admin-classified documents anywhere.",
            "namespace": "other-ns",
            "access_level": "admin",
        },
    )
    assert admin_ok.status_code == 200
    assert admin_ok.json()["access_level"] == "admin"
    assert admin_ok.json()["namespace"] == "other-ns"


def test_kb_stats_permissions_and_namespace_scoping():
    client, _ = _client()

    employee_res = client.get("/api/v1/kb/stats")
    assert employee_res.status_code == 403

    manager_res = client.get(
        "/api/v1/kb/stats",
        headers={"X-User-Role": "manager"},
    )
    assert manager_res.status_code == 200
    body = manager_res.json()
    assert list(body["namespaces"].keys()) == ["langgraph-agentic-rag"]
    assert body["total_vector_count"] == 12

    admin_res = client.get(
        "/api/v1/kb/stats",
        headers={"X-User-Role": "admin"},
    )
    assert admin_res.status_code == 200
    assert admin_res.json()["total_vector_count"] == 17
    assert set(admin_res.json()["namespaces"].keys()) == {
        "langgraph-agentic-rag",
        "other-ns",
    }


def test_production_requires_trusted_proxy_secret(monkeypatch):
    production_settings = Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
        APP_ENV="production",
        DEBUG=False,
    )
    client, _ = _client(production_settings)

    monkeypatch.delenv("AUTH_PROXY_SECRET", raising=False)
    unconfigured = client.get("/api/v1/auth/me")
    assert unconfigured.status_code == 503
    assert unconfigured.json()["code"] == "configuration_error"

    monkeypatch.setenv("AUTH_PROXY_SECRET", "trusted-proxy-secret")
    missing_secret = client.get(
        "/api/v1/auth/me",
        headers={"X-User-Role": "admin", "X-User-Id": "attacker"},
    )
    assert missing_secret.status_code == 403
    assert missing_secret.json()["code"] == "forbidden"

    wrong_secret = client.get(
        "/api/v1/auth/me",
        headers={
            "X-User-Role": "admin",
            "X-Auth-Proxy-Secret": "wrong-secret",
        },
    )
    assert wrong_secret.status_code == 403

    authenticated = client.get(
        "/api/v1/auth/me",
        headers={
            "X-User-Role": "admin",
            "X-User-Id": "alice",
            "X-Auth-Proxy-Secret": "trusted-proxy-secret",
        },
    )
    assert authenticated.status_code == 200
    assert authenticated.json()["role"] == "admin"
    assert authenticated.json()["user_id"] == "alice"


def test_auth_me_reports_effective_role_scope():
    client, _ = _client()

    employee = client.get("/api/v1/auth/me")
    assert employee.status_code == 200
    assert employee.json()["role"] == "employee"
    assert employee.json()["permissions"] == ["chat"]
    assert employee.json()["allowed_access_levels"] == ["employee"]
    assert employee.json()["namespaces"] == ["langgraph-agentic-rag"]

    admin = client.get(
        "/api/v1/auth/me",
        headers={"X-User-Role": "admin", "X-User-Id": "alice"},
    )
    assert admin.status_code == 200
    assert admin.json()["user_id"] == "alice"
    assert admin.json()["allowed_access_levels"] == ["employee", "manager", "admin"]
    assert admin.json()["namespaces"] is None
