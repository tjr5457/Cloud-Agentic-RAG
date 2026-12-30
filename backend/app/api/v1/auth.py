from fastapi import APIRouter, Depends, Response

from app.api.deps import get_app_settings, get_current_user
from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.rbac import UserContext
from app.core.session_auth import (
    SESSION_COOKIE_NAME,
    authenticate_user,
    create_session_token,
    user_context,
)
from app.schemas.auth import AuthMeResponse, LoginRequest, LogoutResponse

router = APIRouter(prefix="/auth", tags=["Identity & RBAC"])


def _me_response(current_user: UserContext) -> AuthMeResponse:
    return AuthMeResponse(
        user_id=current_user.user_id,
        role=current_user.role.value,
        permissions=current_user.permissions,
        allowed_access_levels=current_user.allowed_access_levels,
        namespaces=(
            list(current_user.namespaces)
            if current_user.namespaces is not None
            else None
        ),
    )


@router.post("/login", response_model=AuthMeResponse)
def login(
    payload: LoginRequest,
    response: Response,
    settings: Settings = Depends(get_app_settings),
) -> AuthMeResponse:
    """Authenticate a local account and set a signed HttpOnly session cookie."""
    record = authenticate_user(settings, payload.username, payload.password)
    if record is None:
        raise AuthenticationError("Invalid username or password.")

    token = create_session_token(record.username, settings)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.session_ttl_seconds,
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
        path="/",
    )
    return _me_response(user_context(record, settings))


@router.post("/logout", response_model=LogoutResponse)
def logout(
    response: Response,
    settings: Settings = Depends(get_app_settings),
) -> LogoutResponse:
    """Clear the session cookie. Safe to call even when not logged in."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=settings.session_cookie_secure,
        samesite="lax",
    )
    return LogoutResponse()


@router.get("/me", response_model=AuthMeResponse)
def get_identity(current_user: UserContext = Depends(get_current_user)) -> AuthMeResponse:
    """Return the caller's resolved role, permissions, and document access levels."""
    return _me_response(current_user)
