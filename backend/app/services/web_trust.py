"""Trust screening for web-search evidence.

The internet fallback is the least trusted part of the RAG pipeline. This module
filters search results before they reach the grader or the answer generator:

1. URLs must be valid public HTTPS pages (no shorteners, paste sites, raw IPs,
   credentials in URLs, or insecure HTTP).
2. Sources are ranked by domain reputation (official docs, institutions,
   references, community, unknown).
3. Authoritative sources can stand alone. Community/unknown sources must be
   corroborated by independent registrable domains with overlapping content.
4. Pages containing prompt-injection patterns or too little content are dropped.
5. The aggregated "Tavily answer" is deliberately ignored because it is not a
   verifiable source passage; only accepted source snippets are returned.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from app.schemas.chat import SourceCitation


@dataclass(frozen=True)
class WebCandidate:
    """One structured web result returned by the search provider."""

    title: str
    url: str
    content: str
    score: Optional[float] = None


@dataclass
class FilteredWebEvidence:
    """Trusted web evidence plus an auditable trust report."""

    text: str
    citations: List[SourceCitation]
    accepted: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]
    summary: Dict[str, Any]


OFFICIAL_DOMAINS = frozenset(
    {
        "modelcontextprotocol.io",
        "langchain.com",
        "langchain.dev",
        "langchain-ai.github.io",
        "python.langchain.com",
        "docs.langchain.com",
        "tavily.com",
        "pinecone.io",
        "groq.com",
        "fastapi.tiangolo.com",
        "docs.python.org",
        "python.org",
        "pydantic.dev",
        "react.dev",
        "vitejs.dev",
        "typescriptlang.org",
        "nodejs.org",
        "docs.docker.com",
        "kubernetes.io",
        "postgresql.org",
        "docs.aws.amazon.com",
        "learn.microsoft.com",
        "cloud.google.com",
        "docs.github.com",
        "openai.com",
        "anthropic.com",
        "huggingface.co",
        "docs.astral.sh",
        "npmjs.com",
        "apache.org",
        "redis.io",
        "mongodb.com",
        "sqlite.org",
        "docs.oracle.com",
    }
)

INSTITUTIONAL_DOMAINS = frozenset(
    {
        "w3.org",
        "ietf.org",
        "rfc-editor.org",
        "owasp.org",
        "unicode.org",
        "ieee.org",
        "acm.org",
    }
)
INSTITUTIONAL_SUFFIXES = (".gov", ".edu", ".mil", ".int")

REFERENCE_DOMAINS = frozenset(
    {
        "developer.mozilla.org",
        "wikipedia.org",
        "arxiv.org",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "bbc.co.uk",
        "nature.com",
        "science.org",
        "springer.com",
        "sciencedirect.com",
    }
)

COMMUNITY_DOMAINS = frozenset(
    {
        "github.com",
        "stackoverflow.com",
        "stackexchange.com",
        "dev.to",
        "medium.com",
        "reddit.com",
        "youtube.com",
        "news.ycombinator.com",
        "hashnode.dev",
        "substack.com",
        "freecodecamp.org",
        "geeksforgeeks.org",
        "w3schools.com",
        "tutorialspoint.com",
        "baeldung.com",
        "digitalocean.com",
    }
)

BLOCKED_DOMAINS = frozenset(
    {
        # URL shorteners hide the real destination.
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "is.gd",
        "ow.ly",
        "buff.ly",
        "cutt.ly",
        "shorturl.at",
        "rb.gy",
        # Anonymous paste sites are not accountable sources.
        "pastebin.com",
        "paste.ee",
        "ghostbin.com",
        "rentry.co",
        "telegra.ph",
        "justpaste.it",
    }
)

TIER_SCORES: Dict[str, float] = {
    "official": 0.95,
    "institutional": 0.90,
    "reference": 0.75,
    "community": 0.50,
    "unknown": 0.35,
    "blocked": 0.0,
}
AUTHORITATIVE_TIERS = frozenset({"official", "institutional", "reference"})

_HTTP_SCHEMES = frozenset({"http", "https"})
_SECOND_LEVEL_SUFFIX_MARKERS = frozenset({"co", "com", "net", "org", "gov", "edu", "ac", "ne", "or"})
_CORROBORATION_THRESHOLD = 0.15

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_INJECTION_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)",
        r"disregard\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)",
        r"reveal\s+(the\s+)?(system|hidden|developer)\s+(prompt|instructions?)",
        r"system\s+prompt\s*(is|:)",
        r"you\s+are\s+now\s+(in\s+)?(developer|jailbreak|unrestricted)\s+mode",
        r"override\s+(all\s+)?(safety|security|system)\s+(rules?|instructions?)",
        r"<\s*/?\s*(system|assistant|developer)\s*>",
    )
)

_BLOCK_RE = re.compile(
    r"Title:\s*(?P<title>[^\n]*)\n\s*URL:\s*(?P<url>[^\n]+)\n\s*Content:\s*(?P<content>.*?)"
    r"(?=\n\s*\n\s*Title:|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_.\-]*")


def _normalise_host(host: str) -> str:
    return host.strip().lower().rstrip(".").removeprefix("www.")


def _host_matches(host: str, domains: Set[str] | frozenset[str]) -> bool:
    return any(host == domain or host.endswith(f".{domain}") for domain in domains)


def _registrable_domain(host: str) -> str:
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    if (
        len(parts) >= 3
        and len(parts[-1]) == 2
        and parts[-2] in _SECOND_LEVEL_SUFFIX_MARKERS
    ):
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _classify_domain(host: str) -> Tuple[str, str]:
    """Return (tier, registrable_domain)."""
    normalized = _normalise_host(host)
    registrable = _registrable_domain(normalized)

    if _host_matches(normalized, BLOCKED_DOMAINS) or _host_matches(registrable, BLOCKED_DOMAINS):
        return "blocked", registrable
    if _host_matches(normalized, OFFICIAL_DOMAINS):
        return "official", registrable
    if _host_matches(normalized, INSTITUTIONAL_DOMAINS) or any(
        normalized.endswith(suffix) for suffix in INSTITUTIONAL_SUFFIXES
    ):
        return "institutional", registrable
    if _host_matches(normalized, REFERENCE_DOMAINS):
        return "reference", registrable
    if _host_matches(normalized, COMMUNITY_DOMAINS):
        return "community", registrable
    return "unknown", registrable


def _tokens(text: str) -> Set[str]:
    return {
        token
        for token in _WORD_RE.findall(text.lower())
        if len(token) >= 2 and token not in _STOPWORDS
    }


def _jaccard(left: Set[str], right: Set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _question_overlap(question_tokens: Set[str], text: str) -> float:
    if not question_tokens:
        return 0.0
    text_tokens = _tokens(text)
    return len(question_tokens & text_tokens) / len(question_tokens)


def _contains_prompt_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def _validate_url(url: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (host, rejection_reason)."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return None, "invalid_url"

    if parsed.scheme.lower() not in _HTTP_SCHEMES:
        return None, "invalid_url"
    if parsed.scheme.lower() != "https":
        return None, "insecure_url"
    if parsed.username or parsed.password:
        return None, "credentials_in_url"

    host = parsed.hostname
    if not host:
        return None, "missing_host"

    host = _normalise_host(host)
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return None, "private_host"
    try:
        ipaddress.ip_address(host)
        return None, "ip_literal_host"
    except ValueError:
        pass
    if "xn--" in host:
        return None, "punycode_host"
    if "." not in host:
        return None, "invalid_host"
    return host, None


@dataclass
class _Assessment:
    candidate: WebCandidate
    url: str
    host: str
    domain: str
    tier: str
    score: float
    text: str
    content_tokens: Set[str]
    reason: Optional[str] = None


def _assess(candidate: WebCandidate, question_tokens: Set[str]) -> _Assessment:
    url = (candidate.url or "").strip()
    title = (candidate.title or "").strip()
    content = (candidate.content or "").strip()
    text = f"{title}\n{content}".strip()

    host, url_error = _validate_url(url)
    if url_error or host is None:
        return _Assessment(
            candidate=candidate,
            url=url,
            host="",
            domain="",
            tier="blocked",
            score=0.0,
            text=text,
            content_tokens=_tokens(text),
            reason=url_error or "invalid_url",
        )

    tier, domain = _classify_domain(host)
    # Corroboration compares source passages themselves, not titles, so a
    # shared generic word in a headline cannot manufacture support.
    content_tokens = _tokens(content)
    if tier == "blocked":
        return _Assessment(candidate, url, host, domain, tier, 0.0, text, content_tokens, "blocked_domain")
    if len(content) < 10:
        return _Assessment(candidate, url, host, domain, tier, 0.0, text, content_tokens, "insufficient_content")
    if _contains_prompt_injection(text):
        return _Assessment(
            candidate, url, host, domain, tier, 0.0, text, content_tokens, "prompt_injection_detected"
        )

    score = TIER_SCORES.get(tier, TIER_SCORES["unknown"])
    score += 0.04 * _question_overlap(question_tokens, text)
    if candidate.score is not None:
        try:
            provider_score = max(0.0, min(1.0, float(candidate.score)))
            score += 0.04 * provider_score
        except (TypeError, ValueError):
            pass
    score = round(min(score, 0.99), 3)

    return _Assessment(candidate, url, host, domain, tier, score, text, content_tokens)


def _find_corroborators(
    item: _Assessment, assessments: Sequence[_Assessment]
) -> List[_Assessment]:
    matches: List[_Assessment] = []
    for other in assessments:
        if other is item or other.reason is not None:
            continue
        if other.domain == item.domain:
            continue
        if _jaccard(item.content_tokens, other.content_tokens) >= _CORROBORATION_THRESHOLD:
            matches.append(other)
    return matches


class WebEvidenceFilter:
    """Filters raw web candidates into independently verified evidence."""

    def __init__(self, max_sources: int = 5) -> None:
        self.max_sources = max_sources

    def filter(self, query: str, candidates: Sequence[WebCandidate]) -> FilteredWebEvidence:
        question_tokens = _tokens(query)
        assessments = [_assess(candidate, question_tokens) for candidate in candidates]

        accepted: List[_Assessment] = []
        rejected: List[Dict[str, Any]] = []

        for item in assessments:
            if item.reason is not None:
                rejected.append(self._rejection(item, item.reason))
                continue

            if item.tier in AUTHORITATIVE_TIERS:
                accepted.append(item)
                continue

            corroborators = _find_corroborators(item, assessments)
            if item.tier == "community":
                if corroborators:
                    accepted.append(item)
                else:
                    rejected.append(
                        self._rejection(item, "uncorroborated_community_source")
                    )
                continue

            # Unknown domains need either one authoritative corroborator or at
            # least two independent corroborating domains.
            trusted_corroborators = [
                other for other in corroborators if other.tier in AUTHORITATIVE_TIERS
            ]
            if trusted_corroborators or len(corroborators) >= 2:
                accepted.append(item)
            else:
                rejected.append(self._rejection(item, "untrusted_single_source"))

        accepted, duplicates = self._deduplicate(accepted)
        for duplicate in duplicates:
            rejected.append(self._rejection(duplicate, "duplicate_source"))
        accepted.sort(key=lambda item: item.score, reverse=True)
        selected = accepted[: self.max_sources]

        # Anything that passed screening but was cut by the limit is reported.
        for dropped in accepted[self.max_sources :]:
            rejected.append(self._rejection(dropped, "source_limit_exceeded"))

        filtered_text, citations = self._format(selected)
        summary = {
            "total_candidates": len(candidates),
            "accepted_count": len(selected),
            "rejected_count": len(rejected),
            "accepted_domains": [item.domain for item in selected],
            "accepted_tiers": [item.tier for item in selected],
            "rejected_reasons": self._reason_counts(rejected),
        }
        return FilteredWebEvidence(
            text=filtered_text,
            citations=citations,
            accepted=[self._audit_entry(item) for item in selected],
            rejected=rejected,
            summary=summary,
        )

    @staticmethod
    def _audit_entry(item: _Assessment) -> Dict[str, Any]:
        return {
            "title": item.candidate.title,
            "url": item.url,
            "domain": item.domain,
            "tier": item.tier,
            "score": item.score,
        }

    @staticmethod
    def _rejection(item: _Assessment, reason: str) -> Dict[str, Any]:
        return {
            "title": item.candidate.title,
            "url": item.url,
            "domain": item.domain,
            "tier": item.tier,
            "reason": reason,
        }

    @staticmethod
    def _reason_counts(rejected: Sequence[Dict[str, Any]]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in rejected:
            reason = str(entry.get("reason", "unknown"))
            counts[reason] = counts.get(reason, 0) + 1
        return counts

    @staticmethod
    def _deduplicate(
        accepted: Sequence[_Assessment],
    ) -> Tuple[List[_Assessment], List[_Assessment]]:
        by_url: Dict[str, _Assessment] = {}
        duplicates: List[_Assessment] = []
        for item in accepted:
            key = item.url.rstrip("/").lower()
            existing = by_url.get(key)
            if existing is None:
                by_url[key] = item
            elif item.score > existing.score:
                duplicates.append(existing)
                by_url[key] = item
            else:
                duplicates.append(item)

        unique: List[_Assessment] = []
        for item in sorted(by_url.values(), key=lambda entry: entry.score, reverse=True):
            near_duplicate = any(
                other.domain == item.domain
                and _jaccard(other.content_tokens, item.content_tokens) >= 0.85
                for other in unique
            )
            if near_duplicate:
                duplicates.append(item)
            else:
                unique.append(item)
        return unique, duplicates

    @staticmethod
    def _format(
        selected: Sequence[_Assessment],
    ) -> Tuple[str, List[SourceCitation]]:
        lines: List[str] = []
        citations: List[SourceCitation] = []
        for index, item in enumerate(selected, start=1):
            title = item.candidate.title.strip() or item.domain or item.url
            content = item.candidate.content.strip()
            lines.append(
                f"[Verified Web Source {index} | trust_tier={item.tier} | "
                f"trust_score={item.score:.2f} | domain={item.domain}]\n"
                f"Title: {title}\nURL: {item.url}\nContent: {content}"
            )
            citations.append(
                SourceCitation(
                    source_type="web_search",
                    title=title,
                    url=item.url,
                    snippet=content[:320],
                    trust_tier=item.tier,
                    trust_score=item.score,
                )
            )
        return "\n\n".join(lines), citations


def candidates_from_text(
    web_text: str, citations: Optional[Sequence[SourceCitation]] = None
) -> List[WebCandidate]:
    """Parse legacy formatted search text/citations into structured candidates.

    This keeps compatibility with custom/fake search services that only return
    the old ``(text, citations)`` tuple. Any "Tavily answer:" summary is ignored.
    """
    candidates: List[WebCandidate] = []
    seen_urls: Set[str] = set()

    for match in _BLOCK_RE.finditer(web_text or ""):
        url = match.group("url").strip()
        if url in seen_urls:
            continue
        seen_urls.add(url)
        candidates.append(
            WebCandidate(
                title=match.group("title").strip(),
                url=url,
                content=match.group("content").strip(),
            )
        )

    for citation in citations or []:
        url = (citation.url or "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        candidates.append(
            WebCandidate(
                title=citation.title or url,
                url=url,
                content=citation.snippet or "",
            )
        )

    return candidates
