from fastapi import APIRouter, Depends

from app.api.deps import get_current_user
from app.core.rbac import UserContext
from app.schemas.auth import AuthMeResponse

router = APIRouter(prefix="/auth", tags=["Identity & RBAC"])


@router.get("/me", response_model=AuthMeResponse)
def get_identity(current_user: UserContext = Depends(get_current_user)) -> AuthMeResponse:
    """Return the caller's resolved role, permissions, and document access levels."""
    return AuthMeResponse(
        user_id=current_user.user_id,
        role=current_user.role.value,
        permissions=current_user.permissions,
        allowed_access_levels=current_user.allowed_access_levels,
        namespaces=list(current_user.namespaces) if current_user.namespaces is not None else None,
    )
