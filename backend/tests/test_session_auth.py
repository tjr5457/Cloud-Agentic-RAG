import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.deps import get_app_settings, get_vectorstore_service
from app.core.config import Settings
from app.core.session_auth import (
    SESSION_COOKIE_NAME,
    create_session_token,
    hash_password,
    verify_password,
)
from app.main import create_app
from app.schemas.ingest import KBStatsResponse, NamespaceStats


class FakeVectorStoreService:
    def get_stats(self) -> KBStatsResponse:
        return KBStatsResponse(
            index_name="test-index",
            default_namespace="test-ns",
            dimension=384,
            total_vector_count=3,
            namespaces={"test-ns": NamespaceStats(vector_count=3)},
        )


def _write_users(path: Path, entries) -> None:
    users = []
    for entry in entries:
        record = {
            "username": entry["username"],
            "password_hash": hash_password(entry["password"]),
            "role": entry["role"],
        }
        if "namespaces" in entry:
            record["namespaces"] = entry["namespaces"]
        users.append(record)
    path.write_text(json.dumps({"users": users}), encoding="utf-8")


def _settings(users_file: Path, **overrides) -> Settings:
    values = {
        "GROQ_API_KEY": "test-groq",
        "TAVILY_API_KEY": "test-tavily",
        "PINECONE_API_KEY": "test-pinecone",
        "PINECONE_NAMESPACE": "test-ns",
        "APP_ENV": "production",
        "DEBUG": False,
        "RAG_USERS_FILE": str(users_file),
        "AUTH_SESSION_SECRET": "test-session-secret",
    }
    values.update(overrides)
    return Settings(**values)


def _client(settings: Settings) -> TestClient:
    app = create_app(settings=settings)
    app.dependency_overrides[get_app_settings] = lambda: settings
    app.dependency_overrides[get_vectorstore_service] = lambda: FakeVectorStoreService()
    return TestClient(app)


def _client_with_users(tmp_path: Path, monkeypatch, **overrides) -> tuple[TestClient, Settings]:
    monkeypatch.delenv("AUTH_PROXY_SECRET", raising=False)
    users_file = tmp_path / "users.json"
    _write_users(
        users_file,
        [
            {"username": "admin", "password": "admin-pass", "role": "admin"},
            {"username": "manager", "password": "manager-pass", "role": "manager"},
            {"username": "employee", "password": "employee-pass", "role": "employee"},
        ],
    )
    settings = _settings(users_file, **overrides)
    return _client(settings), settings


def test_password_hashing_roundtrip():
    encoded = hash_password("correct horse battery staple")
    assert encoded.startswith("scrypt$")
    assert "correct horse" not in encoded
    assert verify_password("correct horse battery staple", encoded) is True
    assert verify_password("wrong password", encoded) is False

    # Salts are random, so identical passwords produce different hashes.
    assert hash_password("same-password") != hash_password("same-password")

    assert verify_password("anything", "not-a-valid-hash") is False
    assert verify_password("", encoded) is False


def test_login_sets_httponly_cookie_and_uses_server_side_role(tmp_path, monkeypatch):
    client, _ = _client_with_users(tmp_path, monkeypatch)

    login_res = client.post(
        "/api/v1/auth/login",
        json={"username": " employee ", "password": "employee-pass"},
    )
    assert login_res.status_code == 200
    body = login_res.json()
    assert body["user_id"] == "employee"
    assert body["role"] == "employee"
    assert body["permissions"] == ["chat"]
    assert body["allowed_access_levels"] == ["employee"]
    assert body["namespaces"] == ["test-ns"]

    set_cookie = login_res.headers["set-cookie"].lower()
    assert f"{SESSION_COOKIE_NAME}=" in set_cookie
    assert "httponly" in set_cookie
    assert "samesite=lax" in set_cookie
    assert "path=/" in set_cookie

    me_res = client.get("/api/v1/auth/me")
    assert me_res.status_code == 200
    assert me_res.json()["role"] == "employee"

    # Employee sessions cannot read KB stats; admin sessions can.
    denied = client.get("/api/v1/kb/stats")
    assert denied.status_code == 403

    admin_login = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin-pass"},
    )
    assert admin_login.status_code == 200
    assert admin_login.json()["namespaces"] is None
    allowed = client.get("/api/v1/kb/stats")
    assert allowed.status_code == 200
    assert allowed.json()["total_vector_count"] == 3


def test_session_role_cannot_be_escalated_with_request_headers(tmp_path, monkeypatch):
    client, _ = _client_with_users(tmp_path, monkeypatch)
    client.post(
        "/api/v1/auth/login",
        json={"username": "employee", "password": "employee-pass"},
    )

    res = client.get(
        "/api/v1/auth/me",
        headers={
            "X-User-Role": "admin",
            "X-User-Id": "attacker",
            "X-User-Namespaces": "test-ns,other-ns",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["user_id"] == "employee"
    assert body["role"] == "employee"

    denied = client.get("/api/v1/kb/stats", headers={"X-User-Role": "admin"})
    assert denied.status_code == 403


def test_invalid_credentials_rejected_without_cookie(tmp_path, monkeypatch):
    client, _ = _client_with_users(tmp_path, monkeypatch)

    wrong_password = client.post(
        "/api/v1/auth/login",
        json={"username": "employee", "password": "not-the-password"},
    )
    assert wrong_password.status_code == 401
    assert wrong_password.json()["code"] == "unauthenticated"
    assert SESSION_COOKIE_NAME not in wrong_password.headers.get("set-cookie", "")

    unknown_user = client.post(
        "/api/v1/auth/login",
        json={"username": "nobody", "password": "whatever"},
    )
    assert unknown_user.status_code == 401
    assert unknown_user.json()["code"] == "unauthenticated"

    blank_username = client.post(
        "/api/v1/auth/login",
        json={"username": "   ", "password": "whatever"},
    )
    assert blank_username.status_code == 422


def test_tampered_expired_and_orphaned_session_tokens_are_rejected(tmp_path, monkeypatch):
    client, settings = _client_with_users(tmp_path, monkeypatch)

    # Tampered cookie.
    res = client.get(
        "/api/v1/auth/me",
        headers={"Cookie": f"{SESSION_COOKIE_NAME}=tampered.cookie"},
    )
    assert res.status_code == 401
    assert res.json()["code"] == "unauthenticated"

    # Expired token signed with the real key.
    expired = create_session_token("employee", settings, ttl_seconds=-10)
    res = client.get(
        "/api/v1/auth/me",
        headers={"Cookie": f"{SESSION_COOKIE_NAME}={expired}"},
    )
    assert res.status_code == 401

    # Token for a user that no longer exists in the users file.
    valid_token = create_session_token("manager", settings)
    _write_users(
        Path(settings.users_file),
        [{"username": "admin", "password": "admin-pass", "role": "admin"}],
    )
    res = client.get(
        "/api/v1/auth/me",
        headers={"Cookie": f"{SESSION_COOKIE_NAME}={valid_token}"},
    )
    assert res.status_code == 401


def test_logout_clears_session_cookie(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_PROXY_SECRET", "trusted-proxy-secret")
    users_file = tmp_path / "users.json"
    _write_users(
        users_file,
        [{"username": "admin", "password": "admin-pass", "role": "admin"}],
    )
    client = _client(_settings(users_file))

    login_res = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin-pass"},
    )
    assert login_res.status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 200

    logout_res = client.post("/api/v1/auth/logout")
    assert logout_res.status_code == 200
    assert logout_res.json() == {"status": "logged_out"}

    # Without a session cookie or proxy secret, production access fails closed.
    assert client.get("/api/v1/auth/me").status_code == 403


def test_trusted_proxy_headers_take_priority_over_cookie(tmp_path, monkeypatch):
    client, _ = _client_with_users(tmp_path, monkeypatch)
    monkeypatch.setenv("AUTH_PROXY_SECRET", "trusted-proxy-secret")

    client.post(
        "/api/v1/auth/login",
        json={"username": "employee", "password": "employee-pass"},
    )
    res = client.get(
        "/api/v1/auth/me",
        headers={
            "X-Auth-Proxy-Secret": "trusted-proxy-secret",
            "X-User-Id": "alice",
            "X-User-Role": "admin",
        },
    )
    assert res.status_code == 200
    assert res.json()["user_id"] == "alice"
    assert res.json()["role"] == "admin"


def test_login_requires_users_file_and_signing_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTH_PROXY_SECRET", raising=False)
    monkeypatch.delenv("AUTH_SESSION_SECRET", raising=False)

    missing_file = _settings(tmp_path / "missing-users.json")
    client = _client(missing_file)
    res = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin-pass"},
    )
    assert res.status_code == 503
    assert res.json()["code"] == "configuration_error"

    users_file = tmp_path / "users.json"
    _write_users(
        users_file,
        [{"username": "admin", "password": "admin-pass", "role": "admin"}],
    )
    no_secret = _settings(users_file, AUTH_SESSION_SECRET="")
    client = _client(no_secret)
    res = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin-pass"},
    )
    assert res.status_code == 503
    assert res.json()["code"] == "configuration_error"


def test_session_secret_falls_back_to_proxy_secret(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_PROXY_SECRET", "trusted-proxy-secret")
    users_file = tmp_path / "users.json"
    _write_users(
        users_file,
        [{"username": "admin", "password": "admin-pass", "role": "admin"}],
    )
    settings = _settings(users_file, AUTH_SESSION_SECRET="")
    client = _client(settings)

    res = client.post(
        "/api/v1/auth/login",
        json={"username": "admin", "password": "admin-pass"},
    )
    assert res.status_code == 200
    assert client.get("/api/v1/auth/me").status_code == 200


def test_namespaces_are_read_from_user_record(tmp_path, monkeypatch):
    users_file = tmp_path / "users.json"
    _write_users(
        users_file,
        [
            {
                "username": "scoped",
                "password": "scoped-pass",
                "role": "manager",
                "namespaces": ["special-ns"],
            },
        ],
    )
    client = _client(_settings(users_file))

    login_res = client.post(
        "/api/v1/auth/login",
        json={"username": "scoped", "password": "scoped-pass"},
    )
    assert login_res.status_code == 200
    assert login_res.json()["namespaces"] == ["special-ns"]
    assert login_res.json()["role"] == "manager"
