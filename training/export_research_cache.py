"""Export source-rich local web research into tier-specific supervised JSONL."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine.knowledge_store import knowledge_store


OUTPUT = ROOT / "training" / "data" / "cached_research"
TIERS = ("4_0", "5_0", "6_0")


def _key(record: dict) -> str:
    messages = record.get("messages", [])
    if not isinstance(messages, list):
        return ""
    prompt = next((message.get("content", "") for message in messages
                   if isinstance(message, dict) and message.get("role") == "user"), "")
    return " ".join(re.findall(r"[a-z0-9]+", str(prompt).casefold()))


def _read_existing(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    records = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid cached training JSONL at {path}:{line_number}: {error}") from error
            if isinstance(record, dict):
                records.append(record)
    return records


def _write_atomic(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def export_cache_examples() -> dict[str, int]:
    """Refresh local JSONL exports while keeping previously exported examples."""
    cached = knowledge_store.training_examples()
    fresh = []
    for item in cached:
        query, answer = item["query"].strip(), item["answer"].strip()
        if not query or not answer:
            continue
        fresh.append({
            "messages": [
                {"role": "user", "content": query},
                {"role": "assistant", "content": answer},
            ],
            "category": "web_research",
            "source": {
                "kind": "source-linked web research cache",
                "saved_at": item.get("saved_at", ""),
                "urls": [source["url"] for source in item.get("sources", []) if source.get("url")],
            },
        })

    exported_counts = {}
    for tier in TIERS:
        path = OUTPUT / f"cyran_{tier}.jsonl"
        merged = {_key(record): record for record in _read_existing(path) if _key(record)}
        for record in fresh:
            key = _key(record)
            if key:
                merged[key] = record
        records = list(merged.values())
        if records:
            _write_atomic(path, records)
        exported_counts[tier.replace("_", ".")] = len(records)
    return exported_counts


def main() -> None:
    counts = export_cache_examples()
    total = sum(counts.values())
    print(f"Exported source-rich cached research for training: {total} tier examples.")
    for tier, count in counts.items():
        print(f"Cyran {tier}: {count} examples")
    print(f"Local export directory: {OUTPUT}")


if __name__ == "__main__":
    main()
