from functools import lru_cache
import hmac
import os
from typing import Optional

from fastapi import Cookie, Depends, Header

from app.agent.graph import AgenticRAGService
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    AccessDeniedError,
    AuthenticationError,
    ConfigurationError,
)
from app.core.rbac import Role, UserContext
from app.core.session_auth import SESSION_COOKIE_NAME, resolve_session_user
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


def _identity_from_headers(
    settings: Settings,
    x_user_id: Optional[str],
    x_user_role: Optional[str],
    x_user_namespaces: Optional[str],
) -> UserContext:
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


def _session_identity(session_token: str, settings: Settings) -> UserContext:
    current_user = resolve_session_user(session_token, settings)
    if current_user is None:
        raise AuthenticationError(
            "Session is invalid or expired. Please log in again."
        )
    return current_user


def get_current_user(
    x_user_id: Optional[str] = Header(default=None, alias="X-User-Id"),
    x_user_role: Optional[str] = Header(default=None, alias="X-User-Role"),
    x_user_namespaces: Optional[str] = Header(default=None, alias="X-User-Namespaces"),
    x_auth_proxy_secret: Optional[str] = Header(
        default=None, alias="X-Auth-Proxy-Secret"
    ),
    rag_session: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
    settings: Settings = Depends(get_app_settings),
) -> UserContext:
    """Resolve the caller from a signed login cookie or trusted identity headers.

    Priority:
    1. Outside demo environments, a request carrying ``X-Auth-Proxy-Secret`` is
       validated as coming from the trusted authentication proxy; its headers
       are authoritative.
    2. A valid ``rag_session`` cookie issued by ``POST /api/v1/auth/login``
       identifies a local account. The user's role and namespaces come from
       the server-side users file, never from request headers.
    3. In development/test environments, direct API clients may send the demo
       ``X-User-*`` headers without logging in.

    In production, requests with neither a valid proxy credential nor a session
    cookie fail closed: ``503`` if ``AUTH_PROXY_SECRET`` is unconfigured, ``403``
    otherwise.
    """
    environment = (settings.app_env or "").strip().lower()

    if environment in _DEMO_ENVIRONMENTS:
        if rag_session:
            return _session_identity(rag_session, settings)
        return _identity_from_headers(
            settings, x_user_id, x_user_role, x_user_namespaces
        )

    if x_auth_proxy_secret is not None:
        _require_trusted_proxy(settings, x_auth_proxy_secret)
        return _identity_from_headers(
            settings, x_user_id, x_user_role, x_user_namespaces
        )

    if rag_session:
        return _session_identity(rag_session, settings)

    # Preserve the existing fail-closed response when neither credential exists.
    _require_trusted_proxy(settings, x_auth_proxy_secret)
    return _identity_from_headers(
        settings, x_user_id, x_user_role, x_user_namespaces
    )
