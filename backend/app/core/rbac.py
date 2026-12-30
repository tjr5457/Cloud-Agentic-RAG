"""Role-based access control primitives for the RAG application.

Roles are hierarchical:
- employee: can chat using employee-level knowledge only.
- manager: can chat using employee + manager knowledge and ingest up to manager level.
- admin: can access every knowledge level, namespace, and ingest any level.

Pinecone chunks carry an ``access_level`` metadata field. Legacy chunks
without that field, and chunks with unknown/invalid classifications, fail
closed to admin-only. Re-ingest or update legacy vectors with an explicit
classification before exposing them to employees or managers.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

from app.core.exceptions import AccessDeniedError


class Role(str, Enum):
    EMPLOYEE = "employee"
    MANAGER = "manager"
    ADMIN = "admin"


ROLE_RANK: Dict[Role, int] = {
    Role.EMPLOYEE: 1,
    Role.MANAGER: 2,
    Role.ADMIN: 3,
}

ACCESS_LEVELS: Tuple[Role, ...] = (Role.EMPLOYEE, Role.MANAGER, Role.ADMIN)

ROLE_PERMISSIONS: Dict[Role, FrozenSet[str]] = {
    Role.EMPLOYEE: frozenset({"chat"}),
    Role.MANAGER: frozenset({"chat", "ingest", "kb_stats"}),
    Role.ADMIN: frozenset({"chat", "ingest", "kb_stats"}),
}


@dataclass(frozen=True)
class UserContext:
    """Authenticated/trusted caller identity used for authorization decisions."""

    user_id: str
    role: Role
    # None means unrestricted namespace access (intended for admins).
    namespaces: Optional[Tuple[str, ...]] = None

    @property
    def permissions(self) -> List[str]:
        return sorted(ROLE_PERMISSIONS[self.role])

    @property
    def allowed_access_levels(self) -> List[str]:
        """Document classifications this role may read or ingest."""
        return [
            role.value
            for role in ACCESS_LEVELS
            if ROLE_RANK[role] <= ROLE_RANK[self.role]
        ]

    @property
    def retrieval_access_levels(self) -> Optional[List[str]]:
        """Allowed levels for vector retrieval; None means no metadata filter."""
        if self.role is Role.ADMIN:
            return None
        return self.allowed_access_levels

    def has_permission(self, permission: str) -> bool:
        return permission in ROLE_PERMISSIONS[self.role]

    def require_permission(self, permission: str) -> None:
        if not self.has_permission(permission):
            raise AccessDeniedError(
                f"Role '{self.role.value}' is not allowed to perform '{permission}'."
            )

    def resolve_namespace(self, requested: Optional[str], default_namespace: str) -> str:
        """Resolve the target namespace, blocking cross-namespace access."""
        requested_ns = (requested or "").strip()
        if requested_ns:
            if self.namespaces is None or requested_ns in self.namespaces:
                return requested_ns
            raise AccessDeniedError(
                f"Role '{self.role.value}' cannot access namespace '{requested_ns}'."
            )

        if self.namespaces:
            return self.namespaces[0]
        return default_namespace

    def require_ingest_level(self, access_level: str) -> Role:
        """Ensure the caller may ingest a document with this classification."""
        self.require_permission("ingest")
        try:
            level = Role(str(access_level).strip().lower())
        except ValueError as exc:
            raise AccessDeniedError(f"Unknown document access level '{access_level}'.") from exc

        if ROLE_RANK[level] > ROLE_RANK[self.role]:
            raise AccessDeniedError(
                f"Role '{self.role.value}' cannot ingest documents classified as '{level.value}'."
            )
        return level


def system_admin_context() -> UserContext:
    """Internal context for direct service calls that bypass the HTTP layer."""
    return UserContext(user_id="system", role=Role.ADMIN, namespaces=None)


def document_access_level(metadata: Optional[Dict[str, object]]) -> Role:
    """Read a chunk's classification; missing or invalid metadata fails closed."""
    raw = (metadata or {}).get("access_level")
    if raw is None:
        return Role.ADMIN
    try:
        return Role(str(raw).strip().lower())
    except ValueError:
        # Unknown/invalid metadata must never accidentally grant broad access.
        return Role.ADMIN


def can_access_document(metadata: Optional[Dict[str, object]], role: Role) -> bool:
    """Defense-in-depth check applied after retrieval."""
    if role is Role.ADMIN:
        return True
    level = document_access_level(metadata)
    return ROLE_RANK[level] <= ROLE_RANK[role]


def build_access_filter(access_levels: Optional[Iterable[str]]) -> Optional[Dict[str, object]]:
    """Build a Pinecone metadata filter for allowed classifications.

    ``None`` means unrestricted retrieval. Untagged or invalidly tagged chunks
    are intentionally excluded for non-admin policies.
    """
    if access_levels is None:
        return None

    levels: List[str] = []
    for raw_level in access_levels:
        try:
            levels.append(Role(str(raw_level).strip().lower()).value)
        except ValueError:
            continue

    if not levels:
        # Fail closed if an invalid/empty policy is supplied.
        return {"access_level": {"$in": []}}

    if set(levels) >= {role.value for role in ACCESS_LEVELS}:
        return None

    unique_levels = sorted(set(levels))
    return {"access_level": {"$in": unique_levels}}
