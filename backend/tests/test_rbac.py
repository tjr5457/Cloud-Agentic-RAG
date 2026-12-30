from langchain_core.documents import Document

from app.agent.graph import AgenticRAGService
from app.core.config import Settings
from app.core.rbac import (
    Role,
    UserContext,
    build_access_filter,
    can_access_document,
)
from app.core.exceptions import AccessDeniedError
from app.services.ingestion import IngestionService
from app.services.vectorstore import VectorStoreService
from tests.conftest import FakeLLM, FakeRetriever, FakeWebSearchService


def _settings() -> Settings:
    return Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
        MAX_RETRIES=1,
    )


def _docs():
    return [
        Document(
            page_content="Employee handbook and public policies.",
            metadata={"source": "handbook", "title": "Employee Handbook", "access_level": "employee"},
        ),
        Document(
            page_content="Manager compensation and team planning guidance.",
            metadata={"source": "manager-playbook", "title": "Manager Playbook", "access_level": "manager"},
        ),
        Document(
            page_content="Admin-only security keys and executive acquisition plans.",
            metadata={"source": "admin-secret", "title": "Admin Secret", "access_level": "admin"},
        ),
        Document(
            page_content="Legacy untagged knowledge base article.",
            metadata={"source": "legacy-doc", "title": "Legacy Doc"},
        ),
    ]


def test_role_hierarchy_and_permissions():
    employee = UserContext("e1", Role.EMPLOYEE)
    manager = UserContext("m1", Role.MANAGER)
    admin = UserContext("a1", Role.ADMIN)

    assert employee.allowed_access_levels == ["employee"]
    assert manager.allowed_access_levels == ["employee", "manager"]
    assert admin.allowed_access_levels == ["employee", "manager", "admin"]

    assert employee.permissions == ["chat"]
    assert manager.permissions == ["chat", "ingest", "kb_stats"]
    assert admin.permissions == ["chat", "ingest", "kb_stats"]

    assert employee.retrieval_access_levels == ["employee"]
    assert manager.retrieval_access_levels == ["employee", "manager"]
    assert admin.retrieval_access_levels is None

    assert employee.has_permission("chat")
    assert not employee.has_permission("ingest")
    assert manager.has_permission("ingest")
    assert admin.has_permission("ingest")


def test_document_access_respects_rank_and_fails_closed():
    employee_doc = {"access_level": "employee"}
    manager_doc = {"access_level": "manager"}
    admin_doc = {"access_level": "admin"}
    legacy_doc = {}
    invalid_doc = {"access_level": "superuser"}

    assert can_access_document(employee_doc, Role.EMPLOYEE)
    assert not can_access_document(manager_doc, Role.EMPLOYEE)
    assert not can_access_document(admin_doc, Role.EMPLOYEE)
    assert not can_access_document(legacy_doc, Role.EMPLOYEE)
    assert not can_access_document(invalid_doc, Role.EMPLOYEE)
    assert not can_access_document(legacy_doc, Role.MANAGER)
    assert not can_access_document(invalid_doc, Role.MANAGER)
    assert can_access_document(invalid_doc, Role.ADMIN)

    assert can_access_document(employee_doc, Role.MANAGER)
    assert can_access_document(manager_doc, Role.MANAGER)
    assert not can_access_document(admin_doc, Role.MANAGER)

    assert all(
        can_access_document(doc, Role.ADMIN)
        for doc in (employee_doc, manager_doc, admin_doc, legacy_doc, invalid_doc)
    )


def test_namespace_resolution_blocks_cross_namespace_access():
    employee = UserContext("e1", Role.EMPLOYEE, namespaces=("team-a",))
    admin = UserContext("a1", Role.ADMIN, namespaces=None)

    assert employee.resolve_namespace(None, "default-ns") == "team-a"
    assert employee.resolve_namespace("team-a", "default-ns") == "team-a"
    try:
        employee.resolve_namespace("team-b", "default-ns")
    except AccessDeniedError:
        pass
    else:
        raise AssertionError("Cross-namespace request should be denied")

    assert admin.resolve_namespace("any-namespace", "default-ns") == "any-namespace"
    assert admin.resolve_namespace(None, "default-ns") == "default-ns"


def test_ingest_level_validation():
    employee = UserContext("e1", Role.EMPLOYEE)
    manager = UserContext("m1", Role.MANAGER)
    admin = UserContext("a1", Role.ADMIN)

    for user in (employee,):
        try:
            user.require_ingest_level("employee")
        except AccessDeniedError:
            pass
        else:
            raise AssertionError("Employee ingestion must be denied")

    assert manager.require_ingest_level("employee") is Role.EMPLOYEE
    assert manager.require_ingest_level("manager") is Role.MANAGER
    try:
        manager.require_ingest_level("admin")
    except AccessDeniedError:
        pass
    else:
        raise AssertionError("Manager must not ingest admin documents")

    assert admin.require_ingest_level("admin") is Role.ADMIN


def test_pinecone_access_filter_is_role_scoped_and_fails_closed():
    employee_filter = build_access_filter(["employee"])
    assert employee_filter == {"access_level": {"$in": ["employee"]}}
    assert "$exists" not in str(employee_filter)

    manager_filter = build_access_filter(["employee", "manager"])
    assert manager_filter == {
        "access_level": {"$in": ["employee", "manager"]}
    }
    assert "$exists" not in str(manager_filter)

    assert build_access_filter(None) is None
    assert build_access_filter(["employee", "manager", "admin"]) is None
    assert build_access_filter(["not-a-role"]) == {"access_level": {"$in": []}}


def test_vectorstore_retriever_uses_metadata_filter():
    class FakeVectorStore:
        def __init__(self):
            self.search_kwargs = None

        def as_retriever(self, search_kwargs):
            self.search_kwargs = search_kwargs
            return "retriever"

    settings = _settings()
    service = VectorStoreService(settings=settings)
    fake_store = FakeVectorStore()
    service.get_vectorstore = lambda namespace=None: fake_store  # type: ignore[assignment]

    assert service.get_retriever("team-a", k=2, access_levels=["employee", "manager"]) == "retriever"
    assert fake_store.search_kwargs["k"] == 2
    assert fake_store.search_kwargs["namespace"] == "team-a"
    assert fake_store.search_kwargs["filter"] == {
        "access_level": {"$in": ["employee", "manager"]}
    }

    service.get_retriever("team-a", k=2, access_levels=None)
    assert "filter" not in fake_store.search_kwargs


def test_graph_retrieval_returns_only_documents_allowed_for_role():
    seen_levels = []

    def retriever_factory(_namespace, access_levels):
        seen_levels.append(access_levels)
        return FakeRetriever(docs=_docs())

    service = AgenticRAGService(
        settings=_settings(),
        llm=FakeLLM(route="kb", kb_grade="good"),
        retriever_factory=retriever_factory,
        web_search_service=FakeWebSearchService(),  # type: ignore[arg-type]
    )

    employee_result = service.run(
        "What are the policies?",
        user=UserContext("e1", Role.EMPLOYEE, namespaces=("default-ns",)),
    )
    assert seen_levels[-1] == ["employee"]
    assert {c.title for c in employee_result.citations} == {"Employee Handbook"}

    manager_result = service.run(
        "What are the policies?",
        user=UserContext("m1", Role.MANAGER, namespaces=("default-ns",)),
    )
    assert seen_levels[-1] == ["employee", "manager"]
    assert {c.title for c in manager_result.citations} == {
        "Employee Handbook",
        "Manager Playbook",
    }

    admin_result = service.run(
        "What are the policies?",
        user=UserContext("a1", Role.ADMIN),
    )
    assert seen_levels[-1] is None
    assert {c.title for c in admin_result.citations} == {
        "Employee Handbook",
        "Manager Playbook",
        "Admin Secret",
        "Legacy Doc",
    }


def test_ingestion_writes_access_level_metadata_to_chunks():
    class FakeVectorStore:
        def __init__(self):
            self.docs = []
            self.namespace = None

        def upsert_documents(self, documents, namespace=None):
            self.docs = list(documents)
            self.namespace = namespace
            return len(documents)

    fake_store = FakeVectorStore()
    service = IngestionService(vectorstore_service=fake_store, settings=_settings())  # type: ignore[arg-type]

    response = service.ingest_text(
        title="Manager Guide",
        content="This is confidential manager guidance with enough content to index.",
        source="hr-wiki",
        namespace="team-a",
        access_level="manager",
    )

    assert response.access_level == "manager"
    assert fake_store.namespace == "team-a"
    assert fake_store.docs
    assert all(doc.metadata["access_level"] == "manager" for doc in fake_store.docs)
