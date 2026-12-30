"""Local user accounts and signed session cookies.

Passwords are stored as salted scrypt hashes in a JSON users file (mounted from
the ``rag-users`` Kubernetes secret). Login sessions are stateless signed
cookies: the payload names the user and an expiry time, and is authenticated
with HMAC-SHA256 using a key derived from ``AUTH_SESSION_SECRET`` (falling back
to ``AUTH_PROXY_SECRET``). The user's current role and namespaces are always
read from the users file, so removing or changing an account takes effect
immediately.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.core.config import Settings
from app.core.exceptions import ConfigurationError
from app.core.rbac import Role, UserContext

SESSION_COOKIE_NAME = "rag_session"

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SALT_BYTES = 16
_SCRYPT_MAXMEM = 64 * 1024 * 1024
_MIN_SCRYPT_N = 2**12
_MAX_SCRYPT_N = 2**16


@dataclass(frozen=True)
class UserRecord:
    username: str
    password_hash: str
    role: Role
    namespaces: Optional[Tuple[str, ...]] = None


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(value: str) -> bytes:
    padding = "=" * (-len(value) % 4)
    return base64.b64decode(value + padding, altchars=b"-_", validate=True)


def hash_password(password: str) -> str:
    """Hash a plaintext password with a random salt using scrypt."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must not be empty.")
    salt = os.urandom(_SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM,
        dklen=_SCRYPT_DKLEN,
    )
    return "scrypt${}${}${}${}${}".format(
        _SCRYPT_N,
        _SCRYPT_R,
        _SCRYPT_P,
        _b64encode(salt),
        _b64encode(digest),
    )


def verify_password(password: str, encoded: str) -> bool:
    """Check a password against a stored scrypt hash in constant time."""
    if not isinstance(password, str) or not password or not encoded:
        return False
    try:
        scheme, n_raw, r_raw, p_raw, salt_raw, digest_raw = encoded.split("$")
        if scheme != "scrypt":
            return False
        n, r, p = int(n_raw), int(r_raw), int(p_raw)
        if n < _MIN_SCRYPT_N or n > _MAX_SCRYPT_N or r < 1 or p < 1:
            return False
        salt = _b64decode(salt_raw)
        expected = _b64decode(digest_raw)
        if not salt or not expected:
            return False
        actual = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=_SCRYPT_MAXMEM,
            dklen=len(expected),
        )
        return hmac.compare_digest(actual, expected)
    except (ValueError, TypeError, binascii.Error):
        return False


@lru_cache(maxsize=1)
def _dummy_password_hash() -> str:
    """Hash used to equalise timing when a username does not exist."""
    return hash_password("dummy-password-for-timing")


def _parse_user(entry: object) -> UserRecord:
    if not isinstance(entry, dict):
        raise ConfigurationError("Each entry in the users file must be an object.")
    username = entry.get("username")
    password_hash = entry.get("password_hash")
    role_raw = entry.get("role")
    if not isinstance(username, str) or not username.strip():
        raise ConfigurationError("Each user needs a non-empty 'username'.")
    if not isinstance(password_hash, str) or not password_hash:
        raise ConfigurationError(f"User '{username}' is missing 'password_hash'.")
    try:
        role = Role(str(role_raw).strip().lower())
    except ValueError as exc:
        raise ConfigurationError(
            f"User '{username}' has an invalid role '{role_raw}'."
        ) from exc

    namespaces_raw = entry.get("namespaces")
    namespaces: Optional[Tuple[str, ...]] = None
    if namespaces_raw is not None:
        if not isinstance(namespaces_raw, list) or not all(
            isinstance(item, str) for item in namespaces_raw
        ):
            raise ConfigurationError(
                f"User '{username}' field 'namespaces' must be a list of strings."
            )
        cleaned = tuple(
            dict.fromkeys(item.strip() for item in namespaces_raw if item.strip())
        )
        if cleaned:
            namespaces = cleaned

    return UserRecord(
        username=username.strip(),
        password_hash=password_hash,
        role=role,
        namespaces=namespaces,
    )


def load_users(path: str) -> Dict[str, UserRecord]:
    """Load and validate users from the JSON users file.

    Returns an empty mapping when the file does not exist. A malformed file
    fails closed with a configuration error.
    """
    if not path:
        return {}
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigurationError(
            f"Users file '{path}' could not be read as valid JSON."
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("users"), list):
        raise ConfigurationError("Users file must contain a 'users' list.")

    users: Dict[str, UserRecord] = {}
    for entry in payload["users"]:
        record = _parse_user(entry)
        if record.username in users:
            raise ConfigurationError(
                f"Duplicate username '{record.username}' in users file."
            )
        users[record.username] = record
    return users


def user_context(record: UserRecord, settings: Settings) -> UserContext:
    """Build the RBAC context for a stored user record."""
    if record.namespaces:
        namespaces: Optional[Tuple[str, ...]] = record.namespaces
    elif record.role is Role.ADMIN:
        namespaces = None
    else:
        namespaces = (settings.pinecone_namespace,)
    return UserContext(
        user_id=record.username,
        role=record.role,
        namespaces=namespaces,
    )


def authenticate_user(
    settings: Settings,
    username: str,
    password: str,
) -> Optional[UserRecord]:
    """Verify a username/password pair.

    Raises ConfigurationError when local login has no configured users.
    """
    users = load_users(settings.users_file)
    if not users:
        raise ConfigurationError(
            "Local login is not configured. Create the rag-users secret with a users.json file."
        )

    normalized = (username or "").strip()
    record = users.get(normalized)
    if record is None:
        # Perform the same expensive hash work so timing does not reveal
        # whether the username exists.
        verify_password(password, _dummy_password_hash())
        return None
    if not verify_password(password, record.password_hash):
        return None
    return record


def _session_signing_key(settings: Settings) -> bytes:
    secret = (
        settings.auth_session_secret
        or os.getenv("AUTH_SESSION_SECRET")
        or os.getenv("AUTH_PROXY_SECRET")
        or ""
    ).strip()
    if not secret:
        raise ConfigurationError(
            "AUTH_SESSION_SECRET (or AUTH_PROXY_SECRET) must be configured to sign login sessions."
        )
    return hmac.new(
        secret.encode("utf-8"),
        b"rag-session-cookie-v1",
        hashlib.sha256,
    ).digest()


def create_session_token(
    username: str,
    settings: Settings,
    ttl_seconds: Optional[int] = None,
) -> str:
    """Create a signed, expiring session token containing only the username."""
    ttl = settings.session_ttl_seconds if ttl_seconds is None else ttl_seconds
    now = int(time.time())
    payload = {"sub": username, "iat": now, "exp": now + int(ttl)}
    payload_b64 = _b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signature = hmac.new(
        _session_signing_key(settings),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    return f"{payload_b64}.{_b64encode(signature)}"


def verify_session_token(token: str, settings: Settings) -> Optional[str]:
    """Return the username from a valid, unexpired signed token, else None."""
    if not token or "." not in token:
        return None
    try:
        payload_b64, signature_b64 = token.split(".", 1)
        expected_signature = hmac.new(
            _session_signing_key(settings),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        supplied_signature = _b64decode(signature_b64)
        if not hmac.compare_digest(expected_signature, supplied_signature):
            return None
        payload = json.loads(_b64decode(payload_b64).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        username = payload.get("sub")
        expires_at = payload.get("exp")
        if not isinstance(username, str) or not username:
            return None
        if not isinstance(expires_at, int) or expires_at <= int(time.time()):
            return None
        return username
    except (
        ValueError,
        TypeError,
        binascii.Error,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return None


def resolve_session_user(token: str, settings: Settings) -> Optional[UserContext]:
    """Validate a session cookie and load the user's current record."""
    username = verify_session_token(token, settings)
    if username is None:
        return None
    record = load_users(settings.users_file).get(username)
    if record is None:
        return None
    return user_context(record, settings)
