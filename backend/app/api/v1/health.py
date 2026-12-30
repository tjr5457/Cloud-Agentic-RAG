from fastapi import APIRouter, Depends, Response, status

from app.agent.graph import AgenticRAGService
from app.api.deps import get_agent_service, get_app_settings
from app.core.config import Settings
from app.schemas.health import GraphTopologyResponse, HealthResponse

router = APIRouter(tags=["Health & Diagnostics"])


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Return service status and API key configuration diagnostics."""
    missing = settings.missing_api_keys()
    return HealthResponse(
        status="ok" if not missing else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        groq_configured=bool(settings.groq_api_key),
        tavily_configured=bool(settings.tavily_api_key),
        pinecone_configured=bool(settings.pinecone_api_key),
        missing_keys=missing,
        pinecone_index=settings.pinecone_index_name,
        pinecone_namespace=settings.pinecone_namespace,
        llm_model=settings.groq_model,
    )


@router.get("/health/ready", include_in_schema=False)
def readiness_check(
    response: Response,
    settings: Settings = Depends(get_app_settings),
) -> dict:
    """Readiness probe: fail when required upstream API keys are missing."""
    missing = settings.missing_api_keys()
    if missing:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "not_ready", "missing_keys": missing}
    return {"status": "ready"}


@router.get("/graph", response_model=GraphTopologyResponse)
def get_graph_topology(
    agent_service: AgenticRAGService = Depends(get_agent_service),
) -> GraphTopologyResponse:
    """Return LangGraph node/edge topology for UI visualization."""
    return agent_service.get_topology()
