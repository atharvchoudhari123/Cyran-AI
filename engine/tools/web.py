from __future__ import annotations

import html
import re
import subprocess
import urllib.parse
import urllib.request
from html.parser import HTMLParser


class _DuckDuckGoParser(HTMLParser):
    """Extract readable search-result titles, URLs, and snippets."""

    def __init__(self):
        super().__init__()
        self.results = []
        self._current = None
        self._capture = None
        self._buffer = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set((attrs.get("class") or "").split())

        if "result" in classes and self._current is None:
            self._current = {"title": "", "url": "", "snippet": ""}

        if self._current is None:
            return

        if tag == "a" and "result__a" in classes:
            self._capture = "title"
            self._buffer = []
            self._current["url"] = attrs.get("href", "")
        elif "result__snippet" in classes:
            self._capture = "snippet"
            self._buffer = []

    def handle_endtag(self, tag):
        if self._current is None:
            return

        if self._capture and tag in {"a", "div", "span"}:
            text = " ".join("".join(self._buffer).split())
            if text:
                self._current[self._capture] = text
            self._capture = None
            self._buffer = []

        # End a result once both title and snippet have been captured.
        if tag == "div" and self._current.get("title") and self._current.get("snippet"):
            self.results.append(self._current)
            self._current = None
            self._capture = None
            self._buffer = []

    def handle_data(self, data):
        if self._current is not None and self._capture:
            self._buffer.append(data)


def _clean_url(url: str) -> str:
    if not url:
        return ""
    parsed = urllib.parse.urlparse(url)
    if parsed.path.startswith("/l/"):
        params = urllib.parse.parse_qs(parsed.query)
        url = params.get("uddg", [url])[0]
    return html.unescape(url)


def _fallback_text(text: str, max_chars: int) -> str:
    text = re.sub(r"<script\\b[^>]*>.*?</script>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<style\\b[^>]*>.*?</style>", " ", text, flags=re.I | re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return " ".join(text.split())[:max_chars]


def search_web(query: str, max_results: int = 6, max_chars: int = 12000):
    query = (query or "").strip()
    if not query:
        raise ValueError("Search query is empty.")

    # Return concise search evidence instead of an entire search-engine page.
    # Small local models need readable results, not thousands of lines of HTML.
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X) Cyran/1.0",
            "Accept": "text/html",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read().decode("utf-8", errors="ignore")
    except Exception as urllib_error:
        # On macOS, urllib's Python may not use the OS trust store. Fall back
        # to system curl, which still verifies TLS certificates.
        try:
            response = subprocess.run(
                [
                    "curl", "--fail", "--location", "--silent", "--show-error",
                    "--max-time", "12", "--max-filesize", "5000000",
                    "--user-agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X) Cyran/1.0",
                    "--header", "Accept: text/html", url,
                ],
                check=True,
                capture_output=True,
                timeout=13,
            )
            text = response.stdout.decode("utf-8", errors="ignore")
        except Exception as curl_error:
            return {
                "query": query,
                "source": "duckduckgo",
                "results": [],
                "verified": False,
                "error": f"Web search failed (urllib: {urllib_error}; system curl: {curl_error})",
            }

    parser = _DuckDuckGoParser()
    parser.feed(text)

    results = []
    seen = set()
    for item in parser.results:
        title = " ".join(item.get("title", "").split())
        snippet = " ".join(item.get("snippet", "").split())
        result_url = _clean_url(item.get("url", ""))
        key = (title, result_url)
        if not title or key in seen:
            continue
        seen.add(key)
        results.append({"title": title, "url": result_url, "snippet": snippet})
        if len(results) >= max_results:
            break

    if not results:
        return {
            "query": query,
            "source": "duckduckgo",
            "results": [],
            "verified": False,
            "raw_fallback": _fallback_text(text, max_chars),
            "warning": "No structured search results were extracted; do not treat the fallback as verified facts.",
        }

    return {
        "query": query,
        "source": "duckduckgo",
        "results": results,
        "verified": True,
        "instruction": (
            "Use these search results as evidence. Only state facts supported by "
            "the snippets or linked pages. If the results do not establish an "
            "answer, say that the search did not verify it instead of guessing."
        ),
    }


def fetch_webpage(url: str, max_chars: int = 30000):
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Only HTTP(S) URLs are allowed.")
    request = urllib.request.Request(url, headers={"User-Agent": "Cyran/1.0"})
    with urllib.request.urlopen(request, timeout=15) as response:
        text = response.read().decode("utf-8", errors="ignore")
        return {
            "url": url,
            "content_type": response.headers.get("content-type", ""),
            "content": text[:max_chars],
        }
