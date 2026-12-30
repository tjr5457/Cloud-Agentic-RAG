import asyncio
import io
import threading
import zipfile
from xml.sax.saxutils import escape

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api.deps import (
    get_app_settings,
    get_ingestion_service,
    get_vectorstore_service,
)
from app.core.config import Settings
from app.core.exceptions import IngestionError
from app.main import create_app
from app.schemas.ingest import IngestResponse
from app.services import file_extraction
from app.services.file_extraction import extract_text_from_file
from app.services.ingestion import IngestionService


def _settings() -> Settings:
    return Settings(
        GROQ_API_KEY="test-groq",
        TAVILY_API_KEY="test-tavily",
        PINECONE_API_KEY="test-pinecone",
    )


def _make_docx(text: str) -> bytes:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", xml)
    return buffer.getvalue()


def _make_pdf(text: str) -> bytes:
    safe_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 18 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length "
        + str(len(stream)).encode()
        + b" >>\nstream\n"
        + stream
        + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref_offset = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(out)


def _make_legacy_doc(text: str) -> bytes:
    return b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 64 + text.encode("utf-16-le")


class FakeVectorStore:
    def __init__(self):
        self.docs = []
        self.namespace = None

    def upsert_documents(self, documents, namespace=None):
        self.docs = list(documents)
        self.namespace = namespace
        return len(documents)


def test_extracts_txt_docx_pdf_and_doc():
    txt = extract_text_from_file("notes.txt", b"Plain text notes for the knowledge base.")
    assert "Plain text notes" in txt

    docx = extract_text_from_file(
        "handbook.docx", _make_docx("Employee handbook content from Word.")
    )
    assert "Employee handbook content" in docx

    pdf = extract_text_from_file("manual.pdf", _make_pdf("Hello from PDF content."))
    assert "Hello from PDF" in pdf

    doc = extract_text_from_file(
        "legacy.doc", _make_legacy_doc("Legacy Word document content for testing.")
    )
    assert "Legacy Word document" in doc


def test_rejects_unsupported_empty_and_corrupt_files():
    with pytest.raises(IngestionError):
        extract_text_from_file("virus.exe", b"not allowed content")
    with pytest.raises(IngestionError):
        extract_text_from_file("empty.txt", b"")
    with pytest.raises(IngestionError):
        extract_text_from_file("broken.pdf", b"not a real pdf")
    with pytest.raises(IngestionError):
        extract_text_from_file("broken.docx", b"not a real docx")
    with pytest.raises(IngestionError):
        extract_text_from_file("tiny.txt", b"short")


def test_extracted_text_size_limit_applies_to_all_file_formats(monkeypatch):
    monkeypatch.setattr(file_extraction, "MAX_EXTRACTED_TEXT_CHARS", 40)

    samples = [
        ("large.txt", b"Plain text content that clearly exceeds the configured limit."),
        ("large.md", b"# Markdown heading\n\nContent that exceeds the configured limit."),
        ("large.docx", _make_docx("Word content that clearly exceeds the configured limit.")),
        ("large.pdf", _make_pdf("PDF content that clearly exceeds the configured limit.")),
        (
            "large.doc",
            _make_legacy_doc("Legacy Word content that exceeds the configured limit."),
        ),
    ]
    for filename, data in samples:
        with pytest.raises(IngestionError, match="character limit"):
            extract_text_from_file(filename, data)


def test_rejects_docx_archive_and_decompression_limits(monkeypatch):
    monkeypatch.setattr(file_extraction, "MAX_DOCX_XML_BYTES", 512)
    with pytest.raises(IngestionError, match="decompression limit"):
        extract_text_from_file("bomb.docx", _make_docx("A" * 2000))

    monkeypatch.setattr(file_extraction, "MAX_DOCX_XML_BYTES", 20 * 1024 * 1024)
    monkeypatch.setattr(file_extraction, "MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES", 100)
    with pytest.raises(IngestionError, match="uncompressed archive limit"):
        extract_text_from_file("archive.docx", _make_docx("Archive content limit test."))

    monkeypatch.setattr(
        file_extraction, "MAX_DOCX_TOTAL_UNCOMPRESSED_BYTES", 50 * 1024 * 1024
    )
    monkeypatch.setattr(file_extraction, "MAX_DOCX_ENTRIES", 1)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", "<w:document/>")
        archive.writestr("extra.txt", "extra")
    with pytest.raises(IngestionError, match="too many archive entries"):
        extract_text_from_file("many.docx", buffer.getvalue())


def test_ingest_file_indexes_extracted_text_with_metadata():
    store = FakeVectorStore()
    service = IngestionService(vectorstore_service=store, settings=_settings())  # type: ignore[arg-type]

    response = service.ingest_file(
        filename="hr-policy.pdf",
        data=_make_pdf("HR policy allows twenty days of annual leave."),
        title="HR Policy",
        source="hr-folder",
        namespace="team-a",
        access_level="manager",
    )

    assert response.status == "success"
    assert response.filename == "hr-policy.pdf"
    assert response.source == "hr-folder"
    assert response.access_level == "manager"
    assert response.chunks_indexed == len(store.docs) > 0
    assert store.namespace == "team-a"
    for doc in store.docs:
        assert "twenty days of annual leave" in doc.page_content
        assert doc.metadata["access_level"] == "manager"
        assert doc.metadata["title"] == "HR Policy"
        assert doc.metadata["filename"] == "hr-policy.pdf"
        assert doc.metadata["file_type"] == "pdf"


def _client():
    settings = _settings()
    store = FakeVectorStore()
    service = IngestionService(vectorstore_service=store, settings=settings)  # type: ignore[arg-type]
    app = create_app(settings=settings)
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_ingestion_service] = lambda: service
    app.dependency_overrides[get_vectorstore_service] = lambda: store
    return TestClient(app), store


def test_file_upload_processing_does_not_block_event_loop():
    settings = _settings()
    store = FakeVectorStore()
    app = create_app(settings=settings)
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_vectorstore_service] = lambda: store

    release = threading.Event()
    observed = {}

    class SlowIngestionService:
        def ingest_file(self, **kwargs):
            # The event loop must be free to run the releaser while this worker
            # is blocked. If extraction runs inline, wait() times out.
            observed["ran_in_worker_thread"] = release.wait(timeout=1.0)
            return IngestResponse(
                index_name=settings.pinecone_index_name,
                namespace=kwargs["namespace"] or settings.pinecone_namespace,
                source=kwargs["source"] or kwargs["filename"],
                filename=kwargs["filename"],
                documents_loaded=1,
                chunks_indexed=1,
                access_level=kwargs["access_level"],
            )

    service = SlowIngestionService()
    app.dependency_overrides[get_ingestion_service] = lambda: service

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            async def release_worker():
                await asyncio.sleep(0.05)
                release.set()

            releaser = asyncio.create_task(release_worker())
            response = await client.post(
                "/api/v1/ingest/file",
                headers={"X-User-Role": "manager", "X-User-Id": "m1"},
                files={
                    "file": (
                        "manager-upload.txt",
                        b"Manager upload should execute off the event loop.",
                        "text/plain",
                    )
                },
            )
            await releaser
            return response

    response = asyncio.run(scenario())
    assert response.status_code == 200
    assert observed["ran_in_worker_thread"] is True
    assert response.json()["filename"] == "manager-upload.txt"


def test_file_upload_endpoint_enforces_rbac_and_indexes_file():
    client, store = _client()

    employee_res = client.post(
        "/api/v1/ingest/file",
        headers={"X-User-Role": "employee"},
        files={"file": ("notes.txt", b"Employee cannot upload this document.", "text/plain")},
    )
    assert employee_res.status_code == 403

    too_high_res = client.post(
        "/api/v1/ingest/file",
        headers={"X-User-Role": "manager"},
        data={"access_level": "admin"},
        files={"file": ("notes.txt", b"Manager cannot upload admin documents.", "text/plain")},
    )
    assert too_high_res.status_code == 403

    ok_res = client.post(
        "/api/v1/ingest/file",
        headers={"X-User-Role": "manager", "X-User-Id": "m1"},
        data={"access_level": "manager", "title": "Manager Notes"},
        files={
            "file": (
                "manager-notes.docx",
                _make_docx("Manager notes describing approval workflow."),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["filename"] == "manager-notes.docx"
    assert body["access_level"] == "manager"
    assert body["chunks_indexed"] == len(store.docs) > 0
    assert store.docs[0].metadata["title"] == "Manager Notes"
    assert store.docs[0].metadata["access_level"] == "manager"

    unsupported_res = client.post(
        "/api/v1/ingest/file",
        headers={"X-User-Role": "admin"},
        files={"file": ("script.exe", b"unsupported", "application/octet-stream")},
    )
    assert unsupported_res.status_code == 400
    assert unsupported_res.json()["code"] == "ingestion_error"

    pdf_res = client.post(
        "/api/v1/ingest/file",
        headers={"X-User-Role": "admin"},
        data={"access_level": "admin", "namespace": "other-ns"},
        files={"file": ("admin.pdf", _make_pdf("Admin only PDF content."), "application/pdf")},
    )
    assert pdf_res.status_code == 200
    assert pdf_res.json()["filename"] == "admin.pdf"
    assert pdf_res.json()["namespace"] == "other-ns"
    assert pdf_res.json()["access_level"] == "admin"
