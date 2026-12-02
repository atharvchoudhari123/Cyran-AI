"""Local source-linked web cache with an opt-in-quality gate for training export."""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlparse

from .config_env import get_env


_STOP_WORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it list me of on or tell that the this to what when where which who why with year".split()
)


class ResearchKnowledgeStore:
    """Persist short attributed search snippets for later, similar questions."""

    def __init__(self, path: str | None = None):
        configured = path or get_env("CYRAN_KNOWLEDGE_PATH")
        self.path = Path(configured) if configured else Path(__file__).resolve().parents[1] / "data" / "research_memory.json"
        self._lock = threading.RLock()

    @staticmethod
    def _terms(text: str) -> set[str]:
        return {
            term for term in re.findall(r"[a-z0-9]{2,}", (text or "").lower())
            if term not in _STOP_WORDS
        }

    def _read(self) -> list[dict]:
        try:
            content = json.loads(self.path.read_text(encoding="utf-8"))
            return content if isinstance(content, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _write(self, records: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps(records[-500:], ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.path)

    @staticmethod
    def _training_eligible(query: str, answer: str, entries: list[dict]) -> bool:
        """Only export source-rich, non-personal examples to training."""
        if not query or len(query) > 500 or len(answer.strip()) < 40:
            return False
        if re.search(r"\b(?:password|passcode|ssn|social security|credit card|my\s+(?:phone|address|email|health|symptoms|diagnosis|medication|school|birthday|location))\b", query, re.I):
            return False
        if re.search(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b|\b(?:\+?\d[\d ()-]{8,}\d)\b", query):
            return False
        if re.search(r"\b(?:latest|current|today|yesterday|tomorrow|recent|news|price|pricing|schedule|weather|stock)\b", query, re.I):
            return False
        domains = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            snippet = str(entry.get("snippet", "")).strip()
            url = str(entry.get("url", "")).strip()
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or len(snippet) < 24:
                continue
            domains.add(parsed.hostname.lower().removeprefix("www."))
        return len(domains) >= 2

    def remember(
        self, query: str, result: dict, *, assistant_answer: str = "", model_id: str = ""
    ) -> bool:
        """Cache only structured results; never cache raw pages or failed searches."""
        if not isinstance(result, dict) or result.get("verified") is not True:
            return False
        entries = []
        for item in result.get("results", [])[:4]:
            if not isinstance(item, dict) or not item.get("title") or not item.get("url"):
                continue
            entries.append({
                "title": str(item["title"])[:240],
                "url": str(item["url"])[:1200],
                "snippet": str(item.get("snippet", ""))[:400],
            })
        if not entries:
            return False
        question = str(query or result.get("query", "")).strip()[:500]
        answer = str(assistant_answer or format_research_result({"results": entries})).strip()[:5000]
        record = {
            "query": question,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "results": entries,
            "assistant_answer": answer,
            "model_id": str(model_id or "")[:40],
            "training_eligible": self._training_eligible(question, answer, entries),
        }
        with self._lock:
            records = self._read()
            qterms = self._terms(record["query"])
            records = [r for r in records if self._terms(str(r.get("query", ""))) != qterms]
            records.append(record)
            self._write(records)
        return True

    def training_examples(self) -> list[dict]:
        """Return source-attributed cached Q/A entries suitable for JSONL export."""
        with self._lock:
            records = self._read()
        examples = []
        for record in records:
            if not isinstance(record, dict):
                continue
            query = str(record.get("query", "")).strip()
            entries = record.get("results", [])
            if not isinstance(entries, list):
                continue
            answer = str(record.get("assistant_answer", "")).strip()
            if not answer:
                answer = format_research_result({"results": entries}, cached=True)
            # Older cache entries predate the explicit eligibility flag. Apply
            # the same source and privacy checks before admitting them.
            if not self._training_eligible(query, answer, entries):
                continue
            examples.append({
                "query": query,
                "answer": answer,
                "model_id": str(record.get("model_id", "")),
                "saved_at": str(record.get("saved_at", "")),
                "sources": [
                    {"title": str(entry.get("title", "")), "url": str(entry.get("url", ""))}
                    for entry in entries[:4]
                    if isinstance(entry, dict) and entry.get("url")
                ],
            })
        return examples

    def find(self, query: str, max_age_days: int = 30) -> dict | None:
        terms = self._terms(query)
        if not terms:
            return None
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        best = None
        best_score = 0.0
        with self._lock:
            records = self._read()
        for record in records:
            try:
                saved = datetime.fromisoformat(record["saved_at"])
                if saved.tzinfo is None:
                    saved = saved.replace(tzinfo=timezone.utc)
                if saved < cutoff:
                    continue
            except (KeyError, ValueError, TypeError):
                continue
            old_terms = self._terms(str(record.get("query", "")))
            score = len(terms & old_terms) / len(terms | old_terms) if old_terms else 0.0
            if score > best_score:
                best, best_score = record, score
        # Avoid using a vaguely related answer as if it answered this question.
        return best if best_score >= 0.6 else None


knowledge_store = ResearchKnowledgeStore()


def format_research_result(result: dict, cached: bool = False) -> str:
    items = result.get("results", []) if isinstance(result, dict) else []
    if not items:
        error = result.get("error", "No usable search results were found.") if isinstance(result, dict) else "No usable search results were found."
        return f"I couldn't verify an answer from web search. {error}"
    heading = "Saved web research (" + str(result.get("saved_at", ""))[:10] + ")" if cached else "Web search results (snippets; check the sources for full context):"
    lines = [heading]
    for item in items[:4]:
        title = str(item.get("title", "Untitled source"))
        snippet = str(item.get("snippet", "")).strip()
        url = str(item.get("url", ""))
        lines.append(f"- {title}: {snippet}\n  Source: {url}")
    return "\n".join(lines)
