from __future__ import annotations

import re

from .advanced_agent import advanced_planner
from .agent import agent
from .agent_policy import allowed_tools
from .knowledge_store import format_research_result, knowledge_store
from .response_quality import is_explicit_unknown_response, is_readable_response
from .tools.web import search_web


class AgentOrchestrator:
    """Coordinates planning and safe, deterministic tool execution."""

    def plan(self, user_text: str):
        return advanced_planner.plan(user_text)

    def maybe_tools(self, model_id: str, user_text: str):
        allowed = allowed_tools(model_id)
        decisions = [
            decision
            for decision in agent.choose_tools(user_text)
            if decision.tool in allowed
        ]
        if not decisions:
            return []
        # A close, recent match avoids another network request. It is still
        # attributed and treated as cached search evidence, not model knowledge.
        if any(decision.tool == "web_search" for decision in decisions):
            cached = knowledge_store.find(user_text)
            if cached:
                return [{
                    "tool": "web_search",
                    "reason": "Reused recent source-linked research for a closely matching question.",
                    "result": {
                        "verified": True,
                        "query": cached.get("query", user_text),
                        "results": cached.get("results", []),
                        "assistant_answer": cached.get("assistant_answer", ""),
                        "saved_at": cached.get("saved_at"),
                        "cached": True,
                    },
                }]
        return agent.run(decisions)

    def maybe_tool(self, model_id: str, user_text: str):
        results = self.maybe_tools(model_id, user_text)
        return results[0] if results else None

    def enrich_prompt(self, user_text: str, tool_results):
        if not tool_results:
            return user_text

        if isinstance(tool_results, dict):
            tool_results = [tool_results]

        web_results = [
            item.get("result", {}) for item in tool_results
            if item.get("tool") == "web_search"
        ]
        other_results = [item for item in tool_results if item.get("tool") != "web_search"]
        if web_results and not other_results:
            snippets = []
            for result in web_results:
                for source in result.get("results", [])[:2]:
                    if not isinstance(source, dict) or not source.get("snippet"):
                        continue
                    snippet = " ".join(str(source["snippet"]).split())
                    if len(snippet) > 60:
                        snippet = snippet[:60].rsplit(" ", 1)[0]
                    snippets.append(snippet)
            return f"{user_text}\n\nWeb evidence: {' | '.join(snippets[:2])}"

        evidence_parts = []
        for item in tool_results:
            if item.get("tool") == "web_search":
                result = item.get("result", {})
                snippets = [
                    " ".join(str(source.get("snippet", "")).split())[:88]
                    for source in result.get("results", [])[:2]
                    if isinstance(source, dict) and source.get("snippet")
                ]
                evidence_parts.append("[web evidence; summarize, don't quote] " + " | ".join(snippets))
            else:
                evidence_parts.append(f"[{item['tool']}] {item['result']!r}")
        evidence = "\n\n".join(evidence_parts)

        return (
            user_text
            + "\n\nCyran Advanced tool results. Treat these as evidence; "
            "do not claim anything beyond what they establish:\n"
            + evidence
        )

    @staticmethod
    def _contains_verbatim_snippet(answer: str, results: list[dict], phrase_words: int = 10) -> bool:
        answer_words = re.findall(r"[a-z0-9]+", answer.casefold())
        if len(answer_words) < phrase_words:
            return False
        answer_phrases = {
            tuple(answer_words[index:index + phrase_words])
            for index in range(len(answer_words) - phrase_words + 1)
        }
        for item in results:
            if not isinstance(item, dict):
                continue
            source_words = re.findall(r"[a-z0-9]+", str(item.get("snippet", "")).casefold())
            if any(
                tuple(source_words[index:index + phrase_words]) in answer_phrases
                for index in range(len(source_words) - phrase_words + 1)
            ):
                return True
        return False

    @staticmethod
    def _attach_sources(answer: str, results: list[dict]) -> str:
        sources = [
            f"[{index}] {str(item.get('title', 'Source')).strip()} — {item['url']}"
            for index, item in enumerate(results[:4], start=1)
            if isinstance(item, dict) and item.get("url")
        ]
        if not sources:
            return answer.strip()
        return answer.strip() + "\n\nSources:\n" + "\n".join(sources)

    def cached_research_answer(self, tool_results) -> str | None:
        for item in tool_results or []:
            if item.get("tool") != "web_search":
                continue
            result = item.get("result", {})
            saved = str(result.get("assistant_answer", "")).strip()
            if (
                result.get("cached") and saved
                and not saved.lower().startswith(("web search results", "saved web research"))
                and not self._contains_verbatim_snippet(saved, result.get("results", []))
            ):
                return saved
        return None

    def research_answer(
        self, tool_results, model_id: str = "", user_query: str = "",
        generated_answer: str | None = None,
    ):
        """Use a concise model summary when available; otherwise summarize snippets."""
        for item in tool_results or []:
            if item.get("tool") != "web_search":
                continue
            result = item.get("result", {})
            cached = str(result.get("assistant_answer", "")).strip()
            results = result.get("results", [])
            if (
                generated_answer
                and is_readable_response(generated_answer)
                and not is_explicit_unknown_response(generated_answer)
                and not self._contains_verbatim_snippet(generated_answer, results)
            ):
                answer = self._attach_sources(generated_answer, results)
            elif (
                result.get("cached") and cached
                and not cached.lower().startswith(("web search results", "saved web research"))
                and not self._contains_verbatim_snippet(cached, result.get("results", []))
            ):
                answer = cached
            else:
                answer = format_research_result(result, cached=bool(result.get("cached")))
            knowledge_store.remember(
                result.get("query", "") or user_query, result,
                assistant_answer=answer,
                model_id=model_id,
            )
            return answer
        return None

    def research_unknown(self, user_text: str, model_id: str = "") -> str | None:
        """Search after a failed/uncertain model answer and cache usable sources."""
        query = (user_text or "").strip()
        if not query or len(query) > 1000:
            return None
        terms = knowledge_store._terms(query)
        explicit_search = re.search(
            r"\b(?:search(?: the web| online)?|look (?:this|it) up|research (?:this|online)|find (?:this )?online)\b",
            query,
            re.IGNORECASE,
        )
        factual_lookup = re.match(
            r"^(?:who|when|where|which|how many|how much|what (?:is|are|was|were|year|date|time|company|country|city|model))\b",
            query,
            re.IGNORECASE,
        ) and bool(terms)
        if len(terms) < 2 and not explicit_search and not factual_lookup:
            return None
        cached = knowledge_store.find(query)
        if cached:
            return self.research_answer([{
                "tool": "web_search",
                "result": {
                    "query": cached.get("query", query),
                    "results": cached.get("results", []),
                    "assistant_answer": cached.get("assistant_answer", ""),
                    "saved_at": cached.get("saved_at"),
                    "cached": True,
                },
            }], model_id=model_id)
        try:
            result = search_web(query, max_results=4)
        except Exception as error:
            result = {"query": query, "results": [], "verified": False, "error": str(error)}
        return self.research_answer([{"tool": "web_search", "result": result}], model_id=model_id)


orchestrator = AgentOrchestrator()
