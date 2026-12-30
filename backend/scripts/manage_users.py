"""Create local login accounts and the Kubernetes ``rag-users`` secret.

Examples (run from the ``backend`` directory):

    python -m scripts.manage_users hash-password
    python -m scripts.manage_users create-secret \
        --user admin:admin --user manager:manager --user employee:employee \
        --output rag-users.yaml

``create-secret`` prompts for each password with hidden input, stores only
salted scrypt hashes in ``users.json``, and prints a Kubernetes Secret manifest
that can be applied on the EC2 host with ``sudo k3s kubectl apply -f -``.
The optional third field of ``--user name:role:ns1,ns2`` restricts that account
to specific Pinecone namespaces.
"""

from __future__ import annotations

import argparse
import base64
import getpass
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from app.core.rbac import Role
from app.core.session_auth import hash_password

VALID_ROLES = ", ".join(role.value for role in Role)


def _prompt_password(username: str) -> str:
    password = getpass.getpass(f"Password for {username}: ")
    if len(password) < 8:
        raise SystemExit("Password must be at least 8 characters long.")
    confirmation = getpass.getpass(f"Confirm password for {username}: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")
    return password


def _parse_user_spec(spec: str) -> Dict[str, Any]:
    parts = spec.split(":", 2)
    username = parts[0].strip()
    role = parts[1].strip().lower() if len(parts) > 1 else ""
    if not username:
        raise SystemExit(f"Invalid --user value '{spec}': username is required.")
    if role not in {item.value for item in Role}:
        raise SystemExit(
            f"Invalid role '{role}' for '{username}'. Valid roles: {VALID_ROLES}."
        )
    entry: Dict[str, Any] = {
        "username": username,
        "password_hash": hash_password(_prompt_password(username)),
        "role": role,
    }
    if len(parts) == 3:
        namespaces = [
            item.strip() for item in parts[2].split(",") if item.strip()
        ]
        if namespaces:
            entry["namespaces"] = namespaces
    return entry


def _secret_manifest(name: str, namespace: str, users: List[Dict[str, Any]]) -> str:
    payload = json.dumps({"users": users}, indent=2).encode("utf-8")
    encoded = base64.b64encode(payload).decode("ascii")
    return (
        "apiVersion: v1\n"
        "kind: Secret\n"
        "metadata:\n"
        f"  name: {name}\n"
        f"  namespace: {namespace}\n"
        "type: Opaque\n"
        "data:\n"
        f"  users.json: {encoded}\n"
    )


def _cmd_hash_password(_args: argparse.Namespace) -> None:
    password = getpass.getpass("Password: ")
    if len(password) < 8:
        raise SystemExit("Password must be at least 8 characters long.")
    confirmation = getpass.getpass("Confirm password: ")
    if password != confirmation:
        raise SystemExit("Passwords do not match.")
    print(hash_password(password))


def _cmd_create_secret(args: argparse.Namespace) -> None:
    users: List[Dict[str, Any]] = []
    seen = set()
    for spec in args.user:
        entry = _parse_user_spec(spec)
        if entry["username"] in seen:
            raise SystemExit(f"Duplicate username '{entry['username']}'.")
        seen.add(entry["username"])
        users.append(entry)

    manifest = _secret_manifest(args.name, args.namespace, users)
    if args.output:
        Path(args.output).write_text(manifest, encoding="utf-8")
        print(
            f"Wrote {args.output}. Apply it on the host with:\n"
            f"  sudo k3s kubectl apply -f - < {args.output}",
            file=sys.stderr,
        )
    else:
        print(manifest, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    hash_parser = subparsers.add_parser(
        "hash-password", help="Prompt for a password and print its scrypt hash."
    )
    hash_parser.set_defaults(func=_cmd_hash_password)

    secret_parser = subparsers.add_parser(
        "create-secret",
        help="Prompt for passwords and emit a rag-users Kubernetes Secret manifest.",
    )
    secret_parser.add_argument(
        "--user",
        action="append",
        required=True,
        metavar="USERNAME:ROLE[:NAMESPACE1,NAMESPACE2]",
        help=f"Account to create. Roles: {VALID_ROLES}.",
    )
    secret_parser.add_argument("--name", default="rag-users")
    secret_parser.add_argument("--namespace", default="default")
    secret_parser.add_argument("--output", help="Write manifest to this file.")
    secret_parser.set_defaults(func=_cmd_create_secret)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
