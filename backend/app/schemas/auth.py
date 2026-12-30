from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class LoginRequest(BaseModel):
    """Username/password login payload. The role is never supplied by the client."""

    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)

    @field_validator("username")
    @classmethod
    def _strip_username(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Username must not be empty.")
        return cleaned


class LogoutResponse(BaseModel):
    status: str = "logged_out"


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
