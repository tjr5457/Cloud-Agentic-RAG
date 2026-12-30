from functools import lru_cache
import hmac
import os
from typing import Optional

from fastapi import Depends, Header

from app.agent.graph import AgenticRAGService
from app.core.config import Settings, get_settings
from app.core.exceptions import AccessDeniedError, ConfigurationError
from app.core.rbac import Role, UserContext
from app.services.ingestion import IngestionService
from app.services.vectorstore import VectorStoreService

_DEMO_ENVIRONMENTS = frozenset({"development", "local", "test"})


def _require_trusted_proxy(
    settings: Settings,
    supplied_secret: Optional[str],
) -> None:
    """Block direct client-supplied identity headers outside demo environments."""
    environment = (settings.app_env or "").strip().lower()
    if environment in _DEMO_ENVIRONMENTS:
        return

    expected_secret = (os.getenv("AUTH_PROXY_SECRET") or "").strip()
    if not expected_secret:
        raise ConfigurationError(
            "AUTH_PROXY_SECRET must be configured outside development environments."
        )
    if not supplied_secret or not hmac.compare_digest(
        supplied_secret.strip(), expected_secret
    ):
        raise AccessDeniedError(
            "Request must be authenticated by the trusted authentication proxy."
        )


@lru_cache
def _get_vectorstore_service() -> VectorStoreService:
    return VectorStoreService(settings=get_settings())


@lru_cache
def _get_agent_service() -> AgenticRAGService:
    return AgenticRAGService(
        settings=get_settings(),
        vectorstore_service=_get_vectorstore_service(),
    )


@lru_cache
def _get_ingestion_service() -> IngestionService:
    return IngestionService(
        vectorstore_service=_get_vectorstore_service(),
        settings=get_settings(),
    )


def get_app_settings() -> Settings:
    return get_settings()


def get_vectorstore_service() -> VectorStoreService:
    return _get_vectorstore_service()


def get_agent_service() -> AgenticRAGService:
    return _get_agent_service()


def get_ingestion_service() -> IngestionService:
    return _get_ingestion_service()


def get_current_user(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    x_user_role: Optional[str] = Header(default=None, alias="X-User-Role"),
    x_user_namespaces: Optional[str] = Header(default=None, alias="X-User-Namespaces"),
    x_auth_proxy_secret: Optional[str] = Header(
        default=None, alias="X-Auth-Proxy-Secret"
    ),
    settings: Settings = Depends(get_app_settings),
) -> UserContext:
    """Resolve the caller from trusted identity headers.

    In development/test environments, direct API clients may send the demo
    ``X-User-*`` headers. Outside those environments the request must also
    carry the shared ``X-Auth-Proxy-Secret`` header injected by the trusted
    authentication proxy; the proxy must strip client-supplied identity
    headers before injecting authenticated values.
    """
    _require_trusted_proxy(settings, x_auth_proxy_secret)
    role_value = (x_user_role or Role.EMPLOYEE.value).strip().lower()
    try:
        role = Role(role_value)
    except ValueError as exc:
        allowed = ", ".join(role.value for role in Role)
        raise AccessDeniedError(
            f"Unknown role '{x_user_role}'. Allowed roles: {allowed}."
        ) from exc

    user_id = (x_user_id or "anonymous").strip() or "anonymous"
    parsed_namespaces = tuple(
        dict.fromkeys(
            part.strip()
            for part in (x_user_namespaces or "").split(",")
            if part.strip()
        )
    )
    if parsed_namespaces:
        namespaces: Optional[tuple[str, ...]] = parsed_namespaces
    elif role is Role.ADMIN:
        # Admins are unrestricted across namespaces unless explicitly scoped.
        namespaces = None
    else:
        namespaces = (settings.pinecone_namespace,)

    return UserContext(user_id=user_id, role=role, namespaces=namespaces)
