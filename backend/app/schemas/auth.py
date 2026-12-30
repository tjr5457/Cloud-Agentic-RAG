from typing import List, Optional

from pydantic import BaseModel, Field


class AuthMeResponse(BaseModel):
    """Resolved caller identity, permissions, and document access scope."""

    user_id: str
    role: str
    permissions: List[str] = Field(default_factory=list)
    allowed_access_levels: List[str] = Field(default_factory=list)
    namespaces: Optional[List[str]] = Field(
        default=None,
        description="Allowed namespaces; null means unrestricted (admin).",
    )
