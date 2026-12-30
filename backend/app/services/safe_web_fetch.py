"""SSRF-safe fetching for user-submitted web pages."""

from __future__ import annotations

import ipaddress
import re
import socket
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

MAX_REDIRECTS = 5
MAX_DOWNLOAD_BYTES = 5 * 1024 * 1024
REQUEST_TIMEOUT: Tuple[float, float] = (5.0, 15.0)
ALLOWED_CONTENT_TYPES = frozenset(
    {"text/html", "application/xhtml+xml", "text/plain"}
)
REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
USER_AGENT = "Mozilla/5.0 Agentic-RAG-Production"


class UnsafeUrlError(ValueError):
    """Raised when a URL is not allowed by the SSRF protection policy."""


class WebFetchError(RuntimeError):
    """Raised when fetching or extracting allowed web content fails."""


def _is_public_ip(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def _resolve_host(hostname: str) -> List[ipaddress._BaseAddress]:
    try:
        infos = socket.getaddrinfo(
            hostname,
            443,
            type=socket.SOCK_STREAM,
        )
    except socket.gaierror as exc:
        raise WebFetchError(f"Could not resolve URL host '{hostname}': {exc}") from exc

    addresses: List[ipaddress._BaseAddress] = []
    for info in infos:
        sockaddr = info[4]
        raw_ip = str(sockaddr[0]).split("%", 1)[0]
        try:
            addresses.append(ipaddress.ip_address(raw_ip))
        except ValueError:
            continue
    if not addresses:
        raise WebFetchError(f"Could not resolve URL host '{hostname}'.")
    return addresses


def validate_public_https_url(url: str) -> str:
    """Validate an HTTPS URL and ensure every resolved address is public."""
    if not url or any(ord(char) < 32 for char in url):
        raise UnsafeUrlError("URL is empty or contains control characters.")

    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https":
        raise UnsafeUrlError("Only HTTPS URLs are allowed for ingestion.")
    if parsed.username is not None or parsed.password is not None:
        raise UnsafeUrlError("URLs containing credentials are not allowed.")
    if not parsed.hostname:
        raise UnsafeUrlError("URL must include a hostname.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise UnsafeUrlError(f"URL contains an invalid port: {exc}") from exc
    if port not in (None, 443):
        raise UnsafeUrlError("Only standard HTTPS port 443 is allowed.")

    hostname = parsed.hostname.rstrip(".").lower()
    if (
        hostname in {"localhost", "localhost.localdomain"}
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
    ):
        raise UnsafeUrlError("Local hostnames are not allowed for ingestion.")
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        raise UnsafeUrlError("IP-literal URLs are not allowed for ingestion.")

    for address in _resolve_host(hostname):
        if not _is_public_ip(address):
            raise UnsafeUrlError(
                f"URL host resolves to a non-public network address ({address})."
            )
    return url


def _header_value(headers: Dict[str, str], name: str) -> Optional[str]:
    target = name.lower()
    for key, value in (headers or {}).items():
        if str(key).lower() == target:
            return str(value)
    return None


def _check_connected_peer(response: requests.Response) -> None:
    """Best-effort DNS-rebinding check against the actual connected socket."""
    raw = getattr(response, "raw", None)
    connection = getattr(raw, "_connection", None)
    sock = getattr(connection, "sock", None)
    if sock is None:
        return
    try:
        peer = sock.getpeername()
    except OSError:
        return
    if not peer:
        return
    raw_ip = str(peer[0]).split("%", 1)[0]
    try:
        address = ipaddress.ip_address(raw_ip)
    except ValueError:
        return
    if not _is_public_ip(address):
        raise UnsafeUrlError(
            "URL redirected to a non-public network address."
        )


def _create_session() -> requests.Session:
    session = requests.Session()
    # Do not allow environment proxies to route requests around validation.
    session.trust_env = False
    return session


def _extract_html(raw_text: str, source_url: str) -> Tuple[str, str]:
    soup = BeautifulSoup(raw_text, "html.parser")
    title_tag = soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag else source_url
    for tag in soup(["script", "style", "noscript", "template"]):
        tag.decompose()
    text = soup.get_text("\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line).strip()
    return title or source_url, cleaned


def fetch_safe_document(url: str) -> Document:
    """Fetch a public HTTPS page with redirect, size, and content checks."""
    session = _create_session()
    current_url = url
    try:
        for _ in range(MAX_REDIRECTS + 1):
            validate_public_https_url(current_url)
            try:
                response = session.get(
                    current_url,
                    headers={"User-Agent": USER_AGENT},
                    allow_redirects=False,
                    timeout=REQUEST_TIMEOUT,
                    stream=True,
                )
            except requests.RequestException as exc:
                raise WebFetchError(f"Failed to load URL '{current_url}': {exc}") from exc

            try:
                _check_connected_peer(response)
                if response.status_code in REDIRECT_STATUSES:
                    location = _header_value(response.headers, "Location")
                    if not location:
                        raise WebFetchError(
                            f"Redirect response from '{current_url}' has no Location header."
                        )
                    current_url = urljoin(current_url, location)
                    continue

                if response.status_code < 200 or response.status_code >= 300:
                    raise WebFetchError(
                        f"URL '{current_url}' returned HTTP {response.status_code}."
                    )

                content_type_header = _header_value(response.headers, "Content-Type") or ""
                content_type = content_type_header.split(";", 1)[0].strip().lower()
                if content_type not in ALLOWED_CONTENT_TYPES:
                    raise WebFetchError(
                        f"Unsupported content type '{content_type or 'unknown'}' for URL ingestion."
                    )

                chunks: List[bytes] = []
                total = 0
                try:
                    for chunk in response.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > MAX_DOWNLOAD_BYTES:
                            max_mb = MAX_DOWNLOAD_BYTES // (1024 * 1024)
                            raise WebFetchError(
                                f"URL response exceeds the {max_mb} MB download limit."
                            )
                        chunks.append(chunk)
                except requests.RequestException as exc:
                    raise WebFetchError(
                        f"Failed while reading URL '{current_url}': {exc}"
                    ) from exc

                data = b"".join(chunks)
                encoding = getattr(response, "encoding", None) or "utf-8"
                try:
                    raw_text = data.decode(encoding, errors="replace")
                except LookupError:
                    raw_text = data.decode("utf-8", errors="replace")

                if content_type == "text/plain":
                    lines = [
                        re.sub(r"[ \t]+", " ", line).strip()
                        for line in raw_text.splitlines()
                    ]
                    cleaned = "\n".join(line for line in lines if line).strip()
                    title = current_url
                else:
                    title, cleaned = _extract_html(raw_text, current_url)

                if len(cleaned) < 10:
                    raise WebFetchError(
                        f"No readable text extracted from URL '{current_url}'."
                    )
                return Document(
                    page_content=cleaned,
                    metadata={"source": current_url, "title": title},
                )
            finally:
                response.close()
    finally:
        session.close()

    raise WebFetchError(f"URL '{url}' exceeded the maximum redirect limit.")
