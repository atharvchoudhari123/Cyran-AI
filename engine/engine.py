import re

from .context import build_system_prompt, build_tool_system_prompt, attach_files, detect_mode
from .example_retrieval import retrieve_reviewed_answer
from .agent import registry
from .orchestrator import AgentOrchestrator
from .memory import memory
from .model_registry import get_model, get_checkpoint, normalize_model_id
from .runtime import runtime
from .response_quality import (
    UNREADABLE_FALLBACK,
    is_coding_capability_question,
    language_preference_reply,
    conversational_repair_reply,
    is_explicit_unknown_response,
    is_readable_response,
    is_simple_greeting,
)
from .tools.calculator import calculate


_ARITHMETIC_PREFIX = re.compile(
    r"^(?:what\s+is|what's|whats|calculate|compute|solve)\s+",
    re.IGNORECASE,
)
_ARITHMETIC_CHARACTERS = re.compile(r"^[0-9().+*/%\-\s]+$")
_CODE_BLOCK = re.compile(r"```[a-zA-Z0-9_+#.-]*\s*\n.+?```", re.DOTALL)
_SOURCE_MARKERS = re.compile(
    r"(?m)^\s*(?:def |class |import |from |const |let |var |function |<!doctype html|<html|#!/|package |public class )"
    r"|=>|\breturn\s+[^.!?]+;",
    re.IGNORECASE,
)


def _contains_source_code(text: str) -> bool:
    return bool(_CODE_BLOCK.search(text or "") or _SOURCE_MARKERS.search(text or ""))


def _is_source_code_answer(text: str) -> bool:
    return _contains_source_code(text) and is_readable_response(text)


def _output_budget(mode: str, requested: int, model: dict) -> int:
    if mode == "code":
        # Checkpoints use byte-level tokens, so the normal 512-token reply cap
        # is too short for even a small complete source file.
        return min(4096, max(2048, max(1, requested)))
    return min(max(1, requested), int(model.get("max_new_tokens", 512)))


_CODE_FALLBACK = (
    "I couldn't produce usable source code for that request. "
    "Try asking for a smaller feature or a single file."
)


def _answer_simple_arithmetic(text):
    """Answer plain arithmetic locally, without web search or LM sampling."""
    expression = _ARITHMETIC_PREFIX.sub("", (text or "").strip())
    expression = re.sub(r"[?.!]+\s*$", "", expression).strip()
    expression = re.sub(
        r"(?<=[0-9.)])\s+times\s+(?=[0-9.(])", "*", expression,
        flags=re.IGNORECASE,
    )
    expression = re.sub(
        r"(?<=[0-9.)])\s+multiplied\s+by\s+(?=[0-9.(])", "*", expression,
        flags=re.IGNORECASE,
    )
    expression = re.sub(
        r"(?<=[0-9.)])\s+divided\s+by\s+(?=[0-9.(])", "/", expression,
        flags=re.IGNORECASE,
    )
    expression = re.sub(
        r"(?<=[0-9.)])\s+plus\s+(?=[0-9.(])", "+", expression,
        flags=re.IGNORECASE,
    )
    expression = re.sub(
        r"(?<=[0-9.)])\s+minus\s+(?=[0-9.(])", "-", expression,
        flags=re.IGNORECASE,
    )
    expression = re.sub(
        r"(?<=[0-9.)])\s*[x×]\s*(?=[0-9.(])", "*", expression,
        flags=re.IGNORECASE,
    )
    expression = expression.replace("÷", "/").replace("−", "-")
    if not _ARITHMETIC_CHARACTERS.fullmatch(expression):
        return None
    if not any(operator in expression for operator in "+-*/%"):
        return None
    try:
        result = calculate(expression)
    except (ArithmeticError, SyntaxError, ValueError, OverflowError):
        return None
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return f"{expression} = {result}"


class CyranEngine:
    def __init__(self):
        self.orchestrator = AgentOrchestrator()

    def complete(
        self,
        model_id,
        messages,
        files=None,
        mode="chat",
        max_new_tokens=512,
        plugins=None,
    ):
        # Accept legacy Cyran IDs while using canonical Cyran IDs internally.
        canonical_model_id = normalize_model_id(model_id)
        model = get_model(canonical_model_id)

        if model is None:
            raise ValueError(f"Unknown Cyran model: {model_id}")

        normalized = memory.normalize(messages)

        user_message = ""
        for message in reversed(normalized):
            if message.get("role") == "user":
                user_message = message.get("content", "")
                break
        original_user_message = user_message

        arithmetic_answer = _answer_simple_arithmetic(user_message)
        if arithmetic_answer:
            return arithmetic_answer
        if is_simple_greeting(user_message):
            return "Hi! What can I help you with?"
        if is_coding_capability_question(user_message):
            return "Yes—I can help write, explain, and debug code. Tell me what you want to build and which language you prefer."
        preference_reply = language_preference_reply(user_message)
        if preference_reply:
            return preference_reply
        conversation_reply = conversational_repair_reply(user_message)
        if conversation_reply:
            return conversation_reply

        if mode in (None, "", "chat", "auto"):
            mode = detect_mode(user_message, "auto")

        reviewed_answer = retrieve_reviewed_answer(
            canonical_model_id, user_message, files=files, mode=mode
        )
        if reviewed_answer:
            return reviewed_answer

        tool_results = self.orchestrator.maybe_tools(canonical_model_id, user_message)
        if tool_results:
            user_message = self.orchestrator.enrich_prompt(user_message, tool_results)
            normalized[-1]["content"] = user_message

        system = build_tool_system_prompt(
            model["display_name"],
            mode=mode,
            tools=registry.descriptions(),
            user_message=user_message,
        )

        normalized = attach_files(normalized, files or [])

        final_messages = [
            {"role": "system", "content": system},
            *normalized,
        ]

        checkpoint = get_checkpoint(canonical_model_id)
        answer = runtime.generate(
            checkpoint=checkpoint,
            messages=final_messages,
            max_new_tokens=_output_budget(mode, max_new_tokens, model),
            temperature=float(model.get("temperature", 0.7)),
        )
        if mode == "code" and not _is_source_code_answer(answer):
            # Small scratch checkpoints sometimes answer code requests with
            # prose. Give them a second, code-only attempt instead of returning
            # a web summary or tutorial as if it were the requested deliverable.
            retry_messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are {model['display_name']}. The user asked for source code. "
                        "Return a complete runnable implementation in a fenced code block. "
                        "Do not summarize search results, describe a tutorial, or give links. "
                        "Use concise comments only when useful."
                    ),
                },
                *normalized[1:],
            ]
            answer = runtime.generate(
                checkpoint=checkpoint,
                messages=retry_messages,
                max_new_tokens=_output_budget(mode, max_new_tokens, model),
                temperature=0.2,
            )
        if mode == "code" and not _is_source_code_answer(answer):
            return _CODE_FALLBACK
        if mode != "code" and (
            not is_readable_response(answer)
            or (mode == "chat" and _contains_source_code(answer))
        ):
            repair_messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are {model['display_name']}. Answer the user's request in "
                        "natural, plain English. Use short sentences and everyday words. "
                        "Explain hard terms simply. Be accurate; if unsure, say so."
                    ),
                },
                *normalized[1:],
            ]
            repaired = runtime.generate(
                checkpoint=checkpoint,
                messages=repair_messages,
                max_new_tokens=min(max(1, max_new_tokens), int(model.get("max_new_tokens", 512))),
                temperature=0.25,
            )
            if is_readable_response(repaired) and not is_explicit_unknown_response(repaired):
                answer = repaired

        if mode == "chat" and _contains_source_code(answer):
            answer = "Sorry, I gave you code when you asked for a normal reply. Please ask again and I’ll answer in plain English."

        if mode != "code" and (not is_readable_response(answer) or is_explicit_unknown_response(answer)):
            researched = self.orchestrator.research_unknown(original_user_message, model_id=canonical_model_id)
            if researched:
                return researched
            if not is_readable_response(answer):
                return UNREADABLE_FALLBACK
        if any(item.get("tool") == "web_search" for item in tool_results) and mode != "code":
            return self.orchestrator.research_answer(
                tool_results,
                model_id=canonical_model_id,
                user_query=original_user_message,
                generated_answer=answer,
            )
        return answer

    def stream(
        self,
        model_id,
        messages,
        files=None,
        mode="chat",
        max_new_tokens=512,
        plugins=None,
    ):
        canonical_model_id = normalize_model_id(model_id)
        model = get_model(canonical_model_id)
        if model is None:
            raise ValueError(f"Unknown Cyran model: {model_id}")

        normalized = memory.normalize(messages)
        user_message = ""
        for message in reversed(normalized):
            if message.get("role") == "user":
                user_message = message.get("content", "")
                break
        original_user_message = user_message

        arithmetic_answer = _answer_simple_arithmetic(user_message)
        if arithmetic_answer:
            yield arithmetic_answer
            return
        if is_simple_greeting(user_message):
            yield "Hi! What can I help you with?"
            return
        if is_coding_capability_question(user_message):
            yield "Yes—I can help write, explain, and debug code. Tell me what you want to build and which language you prefer."
            return
        preference_reply = language_preference_reply(user_message)
        if preference_reply:
            yield preference_reply
            return
        conversation_reply = conversational_repair_reply(user_message)
        if conversation_reply:
            yield conversation_reply
            return

        if mode in (None, "", "chat", "auto"):
            mode = detect_mode(user_message, "auto")

        reviewed_answer = retrieve_reviewed_answer(
            canonical_model_id, user_message, files=files, mode=mode
        )
        if reviewed_answer:
            for start in range(0, len(reviewed_answer), 24):
                yield reviewed_answer[start:start + 24]
            return

        tool_results = self.orchestrator.maybe_tools(canonical_model_id, user_message)
        if tool_results:
            user_message = self.orchestrator.enrich_prompt(user_message, tool_results)
            normalized[-1]["content"] = user_message

        system = build_tool_system_prompt(
            model["display_name"],
            mode=mode,
            tools=registry.descriptions(),
            user_message=user_message,
        )
        normalized = attach_files(normalized, files or [])
        final_messages = [{"role": "system", "content": system}, *normalized]

        checkpoint = get_checkpoint(canonical_model_id)
        answer = "".join(runtime.stream(
            checkpoint=checkpoint,
            messages=final_messages,
            max_new_tokens=_output_budget(mode, max_new_tokens, model),
            temperature=float(model.get("temperature", 0.7)),
        ))
        if mode == "code" and not _is_source_code_answer(answer):
            retry_messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are {model['display_name']}. The user asked for source code. "
                        "Return a complete runnable implementation in a fenced code block. "
                        "Do not summarize search results, describe a tutorial, or give links. "
                        "Use concise comments only when useful."
                    ),
                },
                *normalized[1:],
            ]
            answer = runtime.generate(
                checkpoint=checkpoint,
                messages=retry_messages,
                max_new_tokens=_output_budget(mode, max_new_tokens, model),
                temperature=0.2,
            )
        if mode == "code" and not _is_source_code_answer(answer):
            for start in range(0, len(_CODE_FALLBACK), 24):
                yield _CODE_FALLBACK[start:start + 24]
            return
        if mode != "code" and (
            not is_readable_response(answer)
            or (mode == "chat" and _contains_source_code(answer))
        ):
            repair_messages = [
                {
                    "role": "system",
                    "content": (
                        f"You are {model['display_name']}. Answer the user's request in "
                        "natural, plain English. Use short sentences and everyday words. "
                        "Explain hard terms simply. Be accurate; if unsure, say so."
                    ),
                },
                *normalized[1:],
            ]
            repaired = runtime.generate(
                checkpoint=checkpoint,
                messages=repair_messages,
                max_new_tokens=min(max(1, max_new_tokens), int(model.get("max_new_tokens", 512))),
                temperature=0.25,
            )
            if is_readable_response(repaired) and not is_explicit_unknown_response(repaired):
                answer = repaired

        if mode == "chat" and _contains_source_code(answer):
            answer = "Sorry, I gave you code when you asked for a normal reply. Please ask again and I’ll answer in plain English."

        if mode != "code" and (not is_readable_response(answer) or is_explicit_unknown_response(answer)):
            researched = self.orchestrator.research_unknown(original_user_message, model_id=canonical_model_id)
            if researched:
                for start in range(0, len(researched), 24):
                    yield researched[start:start + 24]
                return
            if not is_readable_response(answer):
                yield UNREADABLE_FALLBACK
                return
        if any(item.get("tool") == "web_search" for item in tool_results) and mode != "code":
            answer = self.orchestrator.research_answer(
                tool_results,
                model_id=canonical_model_id,
                user_query=original_user_message,
                generated_answer=answer,
            )
        for start in range(0, len(answer), 24):
            yield answer[start:start + 24]



# Keep historical imports working for integrations that import this class.
NovyrixEngine = CyranEngine
engine = CyranEngine()
