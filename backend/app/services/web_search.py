import logging
from typing import List, Optional, Tuple

from langchain_tavily import TavilySearch

from app.core.config import Settings, get_settings
from app.core.exceptions import ConfigurationError
from app.schemas.chat import SourceCitation
from app.services.web_trust import WebCandidate

logger = logging.getLogger(__name__)


class WebSearchService:
    """Tavily web search wrapper returning formatted text and structured citations."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._tool: Optional[TavilySearch] = None

    @property
    def tool(self) -> TavilySearch:
        if self._tool is None:
            if not self.settings.tavily_api_key:
                raise ConfigurationError("TAVILY_API_KEY is not configured.")
            self._tool = TavilySearch(
                max_results=self.settings.tavily_max_results,
                topic="general",
                include_answer=True,
                include_raw_content=False,
                tavily_api_key=self.settings.tavily_api_key,
            )
        return self._tool

    def search_detailed(self, query: str) -> List[WebCandidate]:
        """Run Tavily search and return individual structured source results.

        The provider's aggregated answer is intentionally not returned: only
        source-bound passages can be verified and cited later in the pipeline.
        """
        logger.info("Executing Tavily web search for query: %s", query)
        result = self.tool.invoke({"query": query})
        if not isinstance(result, dict):
            return []

        candidates: List[WebCandidate] = []
        for item in result.get("results", []) or []:
            if not isinstance(item, dict):
                continue
            candidates.append(
                WebCandidate(
                    title=str(item.get("title", "") or ""),
                    url=str(item.get("url", "") or ""),
                    content=str(item.get("content", "") or ""),
                    score=item.get("score") if isinstance(item.get("score"), (int, float)) else None,
                )
            )
        return candidates

    def search(self, query: str) -> Tuple[str, List[SourceCitation]]:
        """Run Tavily search and return legacy (formatted_text, citations)."""
        candidates = self.search_detailed(query)
        citations: List[SourceCitation] = []
        lines: List[str] = []

        for candidate in candidates:
            title = candidate.title or candidate.url or "Web Result"
            lines.append(
                f"Title: {candidate.title}\nURL: {candidate.url}\nContent: {candidate.content}"
            )
            citations.append(
                SourceCitation(
                    source_type="web_search",
                    title=title,
                    url=candidate.url or None,
                    snippet=candidate.content[:320],
                )
            )

        return "\n\n".join(lines), citations
