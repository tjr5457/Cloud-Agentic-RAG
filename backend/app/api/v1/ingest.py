from typing import Optional

from fastapi import APIRouter, Depends, File, Form, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.deps import (
    get_app_settings,
    get_current_user,
    get_ingestion_service,
    get_vectorstore_service,
)
from app.core.config import Settings
from app.core.exceptions import IngestionError
from app.core.rbac import Role, UserContext
from app.schemas.ingest import (
    IngestResponse,
    IngestTextRequest,
    IngestUrlRequest,
    KBStatsResponse,
)
from app.services.file_extraction import MAX_FILE_SIZE_BYTES
from app.services.ingestion import IngestionService
from app.services.vectorstore import VectorStoreService

router = APIRouter(tags=["Knowledge Base"])


@router.post("/ingest/url", response_model=IngestResponse)
def ingest_url(
    payload: IngestUrlRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    current_user: UserContext = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> IngestResponse:
    """Load, chunk, embed, and upsert a web document into Pinecone."""
    level = current_user.require_ingest_level(payload.access_level)
    namespace = current_user.resolve_namespace(
        payload.namespace, settings.pinecone_namespace
    )
    return ingestion_service.ingest_url(
        url=str(payload.url),
        namespace=namespace,
        access_level=level.value,
    )


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=None, max_length=200),
    source: Optional[str] = Form(default=None, max_length=300),
    namespace: Optional[str] = Form(default=None),
    access_level: str = Form(default="employee"),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    current_user: UserContext = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> IngestResponse:
    """Extract text from a DOC/DOCX/TXT/MD/PDF upload and index it into Pinecone."""
    level = current_user.require_ingest_level(access_level)
    resolved_namespace = current_user.resolve_namespace(
        namespace, settings.pinecone_namespace
    )
    try:
        data = await file.read(MAX_FILE_SIZE_BYTES + 1)
    finally:
        await file.close()
    if len(data) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise IngestionError(f"Uploaded file exceeds the {max_mb} MB limit.")

    # Extraction, chunking, embedding, and Pinecone upserts are blocking work.
    # Keep them off the event loop so health checks and chat requests stay responsive.
    return await run_in_threadpool(
        ingestion_service.ingest_file,
        filename=file.filename or "upload.txt",
        data=data,
        title=title,
        source=source,
        namespace=resolved_namespace,
        access_level=level.value,
    )


@router.post("/ingest/text", response_model=IngestResponse)
def ingest_text(
    payload: IngestTextRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    current_user: UserContext = Depends(get_current_user),
    settings: Settings = Depends(get_app_settings),
) -> IngestResponse:
    """Chunk, embed, and upsert raw text or markdown into Pinecone."""
    level = current_user.require_ingest_level(payload.access_level)
    namespace = current_user.resolve_namespace(
        payload.namespace, settings.pinecone_namespace
    )
    return ingestion_service.ingest_text(
        title=payload.title,
        content=payload.content,
        source=payload.source,
        namespace=namespace,
        access_level=level.value,
    )


@router.get("/kb/stats", response_model=KBStatsResponse)
def get_kb_stats(
    vectorstore_service: VectorStoreService = Depends(get_vectorstore_service),
    current_user: UserContext = Depends(get_current_user),
) -> KBStatsResponse:
    """Return Pinecone index and namespace vector counts."""
    current_user.require_permission("kb_stats")
    stats = vectorstore_service.get_stats()
    if current_user.role is Role.ADMIN:
        return stats

    allowed_namespaces = set(current_user.namespaces or ())
    filtered = {
        name: info
        for name, info in stats.namespaces.items()
        if name in allowed_namespaces
    }
    return stats.model_copy(
        update={
            "namespaces": filtered,
            "total_vector_count": sum(info.vector_count for info in filtered.values()),
        }
    )
