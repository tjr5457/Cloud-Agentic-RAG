import ipaddress
from typing import Dict, List

import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.core.exceptions import IngestionError
from app.services import safe_web_fetch
from app.services.ingestion import IngestionService
from app.services.safe_web_fetch import (
    MAX_DOWNLOAD_BYTES,
    UnsafeUrlError,
    WebFetchError,
    fetch_safe_document,
    validate_public_https_url,
)


def _settings() -> Settings:
    return Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
    )


PUBLIC_IP = ipaddress.ip_address("93.184.216.34")


class FakeResponse:
    def __init__(
        self,
        status_code: int = 200,
        headers: Dict[str, str] | None = None,
        body: bytes = b"",
    ) -> None:
        self.status_code = status_code
        self.headers = headers or {}
        self._body = body
        self.encoding = "utf-8"
        self.closed = False

    def iter_content(self, chunk_size: int = 65536):
        for offset in range(0, len(self._body), chunk_size):
            yield self._body[offset : offset + chunk_size]

    def close(self) -> None:
        self.closed = True


class FakeSession:
    def __init__(self, responses: List[FakeResponse]) -> None:
        self.responses = list(responses)
        self.requested_urls: List[str] = []
        self.closed = False

    def get(self, url: str, **_kwargs):
        self.requested_urls.append(url)
        if not self.responses:
            raise AssertionError(f"Unexpected request to {url}")
        return self.responses.pop(0)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def public_dns(monkeypatch):
    monkeypatch.setattr(
        safe_web_fetch,
        "_resolve_host",
        lambda hostname: [PUBLIC_IP],
    )


def test_blocks_non_https_credentials_ports_ip_literals_and_local_hosts(public_dns):
    blocked_urls = [
        "http://example.com/page",
        "https://user:pass@example.com/page",
        "https://example.com:8443/page",
        "https://127.0.0.1/page",
        "https://[::1]/page",
        "https://169.254.169.254/latest/meta-data/",
        "https://localhost/page",
        "https://service.local/page",
    ]
    for url in blocked_urls:
        with pytest.raises(UnsafeUrlError):
            validate_public_https_url(url)


def test_blocks_hostnames_resolving_to_private_or_mixed_addresses(monkeypatch):
    monkeypatch.setattr(
        safe_web_fetch,
        "_resolve_host",
        lambda hostname: [ipaddress.ip_address("10.0.0.5")],
    )
    with pytest.raises(UnsafeUrlError, match="non-public"):
        validate_public_https_url("https://internal.example/doc")

    monkeypatch.setattr(
        safe_web_fetch,
        "_resolve_host",
        lambda hostname: [
            PUBLIC_IP,
            ipaddress.ip_address("169.254.169.254"),
        ],
    )
    with pytest.raises(UnsafeUrlError, match="non-public"):
        validate_public_https_url("https://mixed.example/doc")


def test_allows_public_https_host(public_dns):
    url = "https://example.com/docs/page"
    assert validate_public_https_url(url) == url


def test_fetches_and_extracts_html_safely(monkeypatch, public_dns):
    body = (
        "<html><head><title>Test Page</title>"
        "<style>.hidden { display: none; }</style></head>"
        "<body><h1>Hello</h1><script>alert('xss')</script>"
        "<p>Useful content for the knowledge base.</p></body></html>"
    ).encode("utf-8")
    session = FakeSession(
        [
            FakeResponse(
                status_code=200,
                headers={"Content-Type": "text/html; charset=utf-8"},
                body=body,
            )
        ]
    )
    monkeypatch.setattr(safe_web_fetch, "_create_session", lambda: session)

    doc = fetch_safe_document("https://example.com/page")

    assert doc.metadata["title"] == "Test Page"
    assert doc.metadata["source"] == "https://example.com/page"
    assert "Hello" in doc.page_content
    assert "Useful content for the knowledge base." in doc.page_content
    assert "alert('xss')" not in doc.page_content
    assert "display: none" not in doc.page_content
    assert session.closed is True
    assert session.responses == []


def test_redirects_are_validated_before_following(monkeypatch, public_dns):
    session = FakeSession(
        [
            FakeResponse(
                status_code=302,
                headers={"Location": "/final"},
            ),
            FakeResponse(
                status_code=200,
                headers={"Content-Type": "text/plain"},
                body=b"Final destination content for ingestion.",
            ),
        ]
    )
    monkeypatch.setattr(safe_web_fetch, "_create_session", lambda: session)

    doc = fetch_safe_document("https://example.com/start")

    assert session.requested_urls == [
        "https://example.com/start",
        "https://example.com/final",
    ]
    assert doc.metadata["source"] == "https://example.com/final"
    assert doc.metadata["title"] == "https://example.com/final"
    assert "Final destination content" in doc.page_content


@pytest.mark.parametrize(
    "location",
    [
        "http://example.com/insecure",
        "http://127.0.0.1/internal",
        "https://169.254.169.254/latest/meta-data/",
        "https://localhost/internal",
    ],
)
def test_redirects_to_unsafe_targets_are_blocked(monkeypatch, public_dns, location):
    session = FakeSession(
        [
            FakeResponse(status_code=302, headers={"Location": location}),
            FakeResponse(status_code=200, headers={"Content-Type": "text/plain"}, body=b"nope"),
        ]
    )
    monkeypatch.setattr(safe_web_fetch, "_create_session", lambda: session)

    with pytest.raises(UnsafeUrlError):
        fetch_safe_document("https://example.com/start")

    assert session.requested_urls == ["https://example.com/start"]


def test_rejects_unsupported_content_types_and_large_responses(monkeypatch, public_dns):
    session = FakeSession(
        [
            FakeResponse(
                status_code=200,
                headers={"Content-Type": "application/pdf"},
                body=b"%PDF-1.4 fake",
            )
        ]
    )
    monkeypatch.setattr(safe_web_fetch, "_resolve_host", lambda _h: [PUBLIC_IP])
    monkeypatch.setattr(safe_web_fetch, "_create_session", lambda: session)
    with pytest.raises(WebFetchError, match="Unsupported content type"):
        fetch_safe_document("https://example.com/file.pdf")

    session = FakeSession(
        [
            FakeResponse(
                status_code=200,
                headers={"Content-Type": "text/plain"},
                body=b"x" * (MAX_DOWNLOAD_BYTES + 1),
            )
        ]
    )
    monkeypatch.setattr(safe_web_fetch, "_create_session", lambda: session)
    with pytest.raises(WebFetchError, match="download limit"):
        fetch_safe_document("https://example.com/huge.txt")


def test_ingestion_service_wraps_unsafe_url_errors(monkeypatch):
    class FakeVectorStore:
        def upsert_documents(self, documents, namespace=None):
            return len(documents)

    service = IngestionService(
        vectorstore_service=FakeVectorStore(),  # type: ignore[arg-type]
        settings=_settings(),
    )

    with pytest.raises(IngestionError, match="HTTPS"):
        service.ingest_url("http://127.0.0.1/internal", access_level="manager")


def test_ingestion_service_indexes_fetched_url_with_access_level(monkeypatch):
    class FakeVectorStore:
        def __init__(self):
            self.docs = []
            self.namespace = None

        def upsert_documents(self, documents, namespace=None):
            self.docs = list(documents)
            self.namespace = namespace
            return len(documents)

    monkeypatch.setattr(
        "app.services.ingestion.fetch_safe_document",
        lambda url: Document(
            page_content="Safe public documentation content for the knowledge base.",
            metadata={"source": url, "title": "Safe Docs"},
        ),
    )
    store = FakeVectorStore()
    service = IngestionService(
        vectorstore_service=store,  # type: ignore[arg-type]
        settings=_settings(),
    )

    response = service.ingest_url(
        "https://example.com/docs",
        namespace="team-a",
        access_level="manager",
    )

    assert response.namespace == "team-a"
    assert response.access_level == "manager"
    assert response.chunks_indexed == len(store.docs) > 0
    assert store.namespace == "team-a"
    assert all(doc.metadata["access_level"] == "manager" for doc in store.docs)
    assert all(doc.metadata["title"] == "Safe Docs" for doc in store.docs)
