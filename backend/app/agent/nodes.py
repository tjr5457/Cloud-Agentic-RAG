import inspect
import logging
from typing import Any, Callable, Dict, Literal, Optional

from app.agent.prompts import (
    DIRECT_ANSWER_PROMPT,
    GENERATE_FROM_KB_PROMPT,
    GENERATE_FROM_WEB_PROMPT,
    INSUFFICIENT_EVIDENCE_ANSWER,
    KB_GRADER_PROMPT,
    REWRITE_QUERY_PROMPT,
    ROUTER_PROMPT,
    WEB_GRADER_PROMPT,
)
from app.agent.state import AgentState, EvidenceGrade, RouteDecision
from app.core.rbac import Role, can_access_document
from app.services.web_search import WebSearchService
from app.services.web_trust import WebEvidenceFilter, candidates_from_text

logger = logging.getLogger(__name__)


def _supports_access_filter(retriever_factory: Callable[..., Any]) -> bool:
    """Detect whether a retriever factory accepts (namespace, access_levels)."""
    try:
        signature = inspect.signature(retriever_factory)
    except (TypeError, ValueError):
        return False
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    return has_varargs or len(positional) >= 2


def build_nodes(
    llm: Any,
    retriever_factory: Callable[..., Any],
    web_search_service: WebSearchService,
    max_retries: int = 1,
    web_evidence_filter: Optional[WebEvidenceFilter] = None,
) -> Dict[str, Any]:
    """Create LangGraph node callables and conditional edge functions."""
    router_llm = llm.with_structured_output(RouteDecision, method="json_mode")
    kb_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")
    web_grader_llm = llm.with_structured_output(EvidenceGrade, method="json_mode")
    evidence_filter = web_evidence_filter or WebEvidenceFilter()

    def route_question(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        decision = router_llm.invoke(ROUTER_PROMPT.format(question=question))
        logger.info("[Router] route=%s", decision.route)
        return {
            "current_query": question,
            "source_used": decision.route,
            "trace": [
                {
                    "node": "route_question",
                    "status": "completed",
                    "detail": f"Routed question to '{decision.route}'",
                    "metadata": {"route": decision.route},
                }
            ],
        }

    def route_after_router(state: AgentState) -> Literal["retrieve_kb", "direct_answer"]:
        if state["source_used"] == "kb":
            return "retrieve_kb"
        return "direct_answer"

    def retrieve_kb(state: AgentState) -> Dict[str, Any]:
        query = state["current_query"]
        namespace = state.get("namespace") or None
        access_levels = state.get("access_levels")
        try:
            user_role = Role(state.get("user_role") or Role.EMPLOYEE.value)
        except ValueError:
            user_role = Role.EMPLOYEE

        if _supports_access_filter(retriever_factory):
            retriever = retriever_factory(namespace, access_levels)
        else:
            retriever = retriever_factory(namespace)
        retrieved_docs = list(retriever.invoke(query) or [])
        # Defense in depth: never rely solely on the vector-store filter.
        docs = [
            doc
            for doc in retrieved_docs
            if can_access_document(getattr(doc, "metadata", None), user_role)
        ]
        logger.info(
            "[KB Retriever] query=%r retrieved=%d authorized=%d role=%s levels=%s",
            query,
            len(retrieved_docs),
            len(docs),
            user_role.value,
            access_levels,
        )
        return {
            "kb_docs": docs,
            "trace": [
                {
                    "node": "retrieve_kb",
                    "status": "completed",
                    "detail": (
                        f"Retrieved {len(docs)} authorized chunk(s) for query: {query}"
                    ),
                    "metadata": {
                        "query": query,
                        "doc_count": len(docs),
                        "user_role": user_role.value,
                        "access_levels": access_levels,
                    },
                }
            ],
        }

    def grade_kb_evidence(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        kb_docs = state.get("kb_docs", [])

        if not kb_docs:
            grade_value = "weak"
        else:
            context = "\n\n".join(
                f"Source: {doc.metadata.get('source')}\n{doc.page_content}"
                for doc in kb_docs
            )
            grade = kb_grader_llm.invoke(
                KB_GRADER_PROMPT.format(question=question, context=context)
            )
            grade_value = grade.grade

        logger.info("[KB Grader] grade=%s", grade_value)
        return {
            "kb_grade": grade_value,
            "trace": [
                {
                    "node": "grade_kb_evidence",
                    "status": "completed",
                    "detail": f"Private KB evidence graded as '{grade_value}'",
                    "metadata": {"grade": grade_value},
                }
            ],
        }

    def decide_after_kb_grade(
        state: AgentState,
    ) -> Literal["generate_from_kb", "search_web"]:
        if state["kb_grade"] == "good":
            return "generate_from_kb"
        return "search_web"

    def search_web(state: AgentState) -> Dict[str, Any]:
        query = state["current_query"]
        detailed_search = getattr(web_search_service, "search_detailed", None)
        if callable(detailed_search):
            candidates = list(detailed_search(query) or [])
        else:
            raw_text, raw_citations = web_search_service.search(query)
            candidates = candidates_from_text(raw_text, raw_citations)

        filtered = evidence_filter.filter(query, candidates)
        citation_dicts = [citation.model_dump() for citation in filtered.citations]
        trust_state = {
            **filtered.summary,
            "accepted": filtered.accepted,
            "rejected": filtered.rejected,
        }
        logger.info(
            "[Web Trust Filter] query=%r candidates=%d accepted=%d rejected=%d",
            query,
            len(candidates),
            len(citation_dicts),
            len(filtered.rejected),
        )
        return {
            "web_results": filtered.text,
            "web_citations": citation_dicts,
            "web_trust": trust_state,
            "source_used": "web",
            "trace": [
                {
                    "node": "search_web",
                    "status": "completed",
                    "detail": (
                        f"Verified {len(citation_dicts)} of {len(candidates)} web source(s); "
                        f"rejected {len(filtered.rejected)} unreliable/uncorroborated result(s)"
                    ),
                    "metadata": {
                        "query": query,
                        "candidate_count": len(candidates),
                        "result_count": len(citation_dicts),
                        "rejected_count": len(filtered.rejected),
                        "accepted_domains": filtered.summary.get("accepted_domains", []),
                        "rejected_reasons": filtered.summary.get("rejected_reasons", {}),
                    },
                }
            ],
        }

    def grade_web_evidence(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        web_results = state.get("web_results", "")
        if not web_results.strip():
            grade_value = "weak"
        else:
            grade = web_grader_llm.invoke(
                WEB_GRADER_PROMPT.format(question=question, web_results=web_results)
            )
            grade_value = grade.grade

        logger.info("[Web Grader] grade=%s", grade_value)
        return {
            "web_grade": grade_value,
            "trace": [
                {
                    "node": "grade_web_evidence",
                    "status": "completed",
                    "detail": f"Web search evidence graded as '{grade_value}'",
                    "metadata": {"grade": grade_value},
                }
            ],
        }

    def decide_after_web_grade(
        state: AgentState,
    ) -> Literal["generate_from_web", "rewrite_query", "answer_insufficient"]:
        if state["web_grade"] == "good":
            return "generate_from_web"
        if state["retry_count"] < max_retries:
            return "rewrite_query"
        return "answer_insufficient"

    def rewrite_query(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        retry_count = state["retry_count"] + 1
        rewritten = llm.invoke(
            REWRITE_QUERY_PROMPT.format(question=question)
        ).content.strip()
        logger.info("[Rewriter] retry=%d rewritten=%r", retry_count, rewritten)
        return {
            "current_query": rewritten,
            "retry_count": retry_count,
            "trace": [
                {
                    "node": "rewrite_query",
                    "status": "completed",
                    "detail": f"Rewrote query (retry {retry_count}): {rewritten}",
                    "metadata": {"rewritten_query": rewritten, "retry_count": retry_count},
                }
            ],
        }

    def generate_from_kb(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        context = "\n\n".join(
            f"[KB Source: {doc.metadata.get('source')}]\n{doc.page_content}"
            for doc in state["kb_docs"]
        )
        answer = llm.invoke(
            GENERATE_FROM_KB_PROMPT.format(question=question, context=context)
        ).content
        return {
            "answer": answer,
            "source_used": "private_kb",
            "trace": [
                {
                    "node": "generate_from_kb",
                    "status": "completed",
                    "detail": "Generated grounded answer from Private KB",
                    "metadata": {"source_used": "private_kb"},
                }
            ],
        }

    def generate_from_web(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        web_context = state["web_results"]
        answer = llm.invoke(
            GENERATE_FROM_WEB_PROMPT.format(
                question=question, web_context=web_context
            )
        ).content
        return {
            "answer": answer,
            "source_used": "web_search",
            "trace": [
                {
                    "node": "generate_from_web",
                    "status": "completed",
                    "detail": "Generated grounded answer from Tavily Web Search",
                    "metadata": {"source_used": "web_search"},
                }
            ],
        }

    def direct_answer(state: AgentState) -> Dict[str, Any]:
        question = state["question"]
        answer = llm.invoke(
            DIRECT_ANSWER_PROMPT.format(question=question)
        ).content
        return {
            "answer": answer,
            "source_used": "direct",
            "trace": [
                {
                    "node": "direct_answer",
                    "status": "completed",
                    "detail": "Generated direct conversational response",
                    "metadata": {"source_used": "direct"},
                }
            ],
        }

    def answer_insufficient(state: AgentState) -> Dict[str, Any]:
        return {
            "answer": INSUFFICIENT_EVIDENCE_ANSWER,
            "source_used": "insufficient_evidence",
            "trace": [
                {
                    "node": "answer_insufficient",
                    "status": "completed",
                    "detail": "Returned insufficient evidence fallback after retry limit",
                    "metadata": {"source_used": "insufficient_evidence"},
                }
            ],
        }

    return {
        "route_question": route_question,
        "route_after_router": route_after_router,
        "retrieve_kb": retrieve_kb,
        "grade_kb_evidence": grade_kb_evidence,
        "decide_after_kb_grade": decide_after_kb_grade,
        "search_web": search_web,
        "grade_web_evidence": grade_web_evidence,
        "decide_after_web_grade": decide_after_web_grade,
        "rewrite_query": rewrite_query,
        "generate_from_kb": generate_from_kb,
        "generate_from_web": generate_from_web,
        "direct_answer": direct_answer,
        "answer_insufficient": answer_insufficient,
    }
