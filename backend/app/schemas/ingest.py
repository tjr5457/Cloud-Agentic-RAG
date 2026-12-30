from typing import Dict, Literal, Optional
from pydantic import BaseModel, Field, HttpUrl

AccessLevel = Literal["employee", "manager", "admin"]


class IngestUrlRequest(BaseModel):
    """Ingest a web document URL into the Pinecone private knowledge base."""

    url: HttpUrl = Field(..., description="Web page URL to scrape, chunk, and index")
    namespace: Optional[str] = Field(
        default=None,
        description="Target Pinecone namespace (defaults to configured PINECONE_NAMESPACE)",
    )
    access_level: AccessLevel = Field(
        default="employee",
        description="Minimum role allowed to retrieve this document (employee, manager, or admin)",
    )


class IngestTextRequest(BaseModel):
    """Ingest raw text or markdown into the Pinecone private knowledge base."""

    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=10, max_length=200000)
    source: str = Field(default="manual-upload", max_length=300)
    namespace: Optional[str] = Field(default=None)
    access_level: AccessLevel = Field(
        default="employee",
        description="Minimum role allowed to retrieve this document (employee, manager, or admin)",
    )


class IngestResponse(BaseModel):
    """Ingestion summary response."""

    status: str = "success"
    index_name: str
    namespace: str
    source: str
    documents_loaded: int
    chunks_indexed: int
    access_level: AccessLevel = "employee"
    filename: Optional[str] = None


class NamespaceStats(BaseModel):
    vector_count: int = 0


class KBStatsResponse(BaseModel):
    """Pinecone index and namespace statistics."""

    index_name: str
    default_namespace: str
    dimension: int
    total_vector_count: int
    namespaces: Dict[str, NamespaceStats] = Field(default_factory=dict)
