import logging
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import Settings, get_settings
from app.core.exceptions import IngestionError
from app.schemas.ingest import IngestResponse
from app.services.file_extraction import extract_text_from_file, sanitize_filename
from app.services.safe_web_fetch import (
    UnsafeUrlError,
    WebFetchError,
    fetch_safe_document,
)
from app.services.vectorstore import VectorStoreService

logger = logging.getLogger(__name__)


class IngestionService:
    """Loads web pages or text, splits into chunks, and indexes into Pinecone."""

    def __init__(
        self,
        vectorstore_service: Optional[VectorStoreService] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.vectorstore_service = vectorstore_service or VectorStoreService(self.settings)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            add_start_index=True,
        )

    def ingest_url(
        self,
        url: str,
        namespace: Optional[str] = None,
        access_level: str = "employee",
    ) -> IngestResponse:
        """Load a web page, chunk its content, and upsert chunks into Pinecone."""
        ns = namespace or self.settings.pinecone_namespace
        logger.info(
            "Ingesting URL '%s' into namespace '%s' at access level '%s'",
            url,
            ns,
            access_level,
        )
        try:
            raw_docs = [fetch_safe_document(url)]
        except (UnsafeUrlError, WebFetchError) as exc:
            logger.warning("Blocked or failed URL ingestion for '%s': %s", url, exc)
            raise IngestionError(str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to load URL '%s'", url)
            raise IngestionError(f"Failed to load URL '{url}': {exc}") from exc

        if not raw_docs:
            raise IngestionError(f"No content extracted from URL '{url}'.")

        for doc in raw_docs:
            doc.metadata["source"] = doc.metadata.get("source") or url
            doc.metadata["title"] = doc.metadata.get("title") or url
            doc.metadata["access_level"] = access_level

        chunks = self.splitter.split_documents(raw_docs)
        if not chunks:
            raise IngestionError(f"Document splitting produced 0 chunks for '{url}'.")

        count = self.vectorstore_service.upsert_documents(chunks, namespace=ns)
        return IngestResponse(
            index_name=self.settings.pinecone_index_name,
            namespace=ns,
            source=url,
            documents_loaded=len(raw_docs),
            chunks_indexed=count,
            access_level=access_level,
        )

    def ingest_file(
        self,
        filename: str,
        data: bytes,
        title: Optional[str] = None,
        source: Optional[str] = None,
        namespace: Optional[str] = None,
        access_level: str = "employee",
    ) -> IngestResponse:
        """Extract text from an uploaded DOC/DOCX/TXT/MD/PDF and index it."""
        ns = namespace or self.settings.pinecone_namespace
        safe_name = sanitize_filename(filename)
        extracted_text = extract_text_from_file(safe_name, data)
        resolved_title = (title or Path(safe_name).stem or safe_name).strip()[:200]
        resolved_source = (source or safe_name).strip()[:300]
        logger.info(
            "Ingesting uploaded file '%s' into namespace '%s' at access level '%s'",
            safe_name,
            ns,
            access_level,
        )

        doc = Document(
            page_content=extracted_text,
            metadata={
                "source": resolved_source,
                "title": resolved_title,
                "access_level": access_level,
                "filename": safe_name,
                "file_type": Path(safe_name).suffix.lower().lstrip("."),
            },
        )
        chunks = self.splitter.split_documents([doc])
        if not chunks:
            raise IngestionError(f"Document splitting produced 0 chunks for '{safe_name}'.")

        count = self.vectorstore_service.upsert_documents(chunks, namespace=ns)
        return IngestResponse(
            index_name=self.settings.pinecone_index_name,
            namespace=ns,
            source=resolved_source,
            filename=safe_name,
            documents_loaded=1,
            chunks_indexed=count,
            access_level=access_level,
        )

    def ingest_text(
        self,
        title: str,
        content: str,
        source: str = "manual-upload",
        namespace: Optional[str] = None,
        access_level: str = "employee",
    ) -> IngestResponse:
        """Split raw text/markdown and upsert chunks into Pinecone."""
        ns = namespace or self.settings.pinecone_namespace
        logger.info(
            "Ingesting manual text '%s' into namespace '%s' at access level '%s'",
            title,
            ns,
            access_level,
        )
        doc = Document(
            page_content=content,
            metadata={
                "source": source,
                "title": title,
                "access_level": access_level,
            },
        )
        chunks = self.splitter.split_documents([doc])
        if not chunks:
            raise IngestionError("Text splitting produced 0 chunks.")

        count = self.vectorstore_service.upsert_documents(chunks, namespace=ns)
        return IngestResponse(
            index_name=self.settings.pinecone_index_name,
            namespace=ns,
            source=source,
            documents_loaded=1,
            chunks_indexed=count,
            access_level=access_level,
        )
