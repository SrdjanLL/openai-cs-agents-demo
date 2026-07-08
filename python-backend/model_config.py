from __future__ import annotations

from typing import Any, List

from agents import set_default_openai_api


def configure_models() -> None:
    """Switch the Agents SDK to the Chat Completions API.

    OpenRouter (and most OpenAI-compatible providers) only support the
    Chat Completions API, not the Responses API.  The base_url and api_key
    are read from OPENAI_BASE_URL / OPENAI_API_KEY in the environment.
    """
    set_default_openai_api("chat_completions")


def sanitize_input_items(items: List[Any]) -> List[Any]:
    """Ensure every function_call has a matching function_call_output.

    The Chat Completions API rejects conversations where an assistant message
    contains tool_calls without corresponding tool-role responses.  Handoff
    tool calls produced by the Agents SDK sometimes lack a persisted output
    in the serialized history.  This function injects a synthetic output for
    any orphaned call so downstream providers accept the payload.
    """
    call_ids_seen: set[str] = set()
    output_call_ids: set[str] = set()

    for item in items:
        if isinstance(item, dict):
            if item.get("type") == "function_call":
                call_id = item.get("call_id") or item.get("id")
                if call_id:
                    call_ids_seen.add(call_id)
            elif item.get("type") == "function_call_output":
                call_id = item.get("call_id")
                if call_id:
                    output_call_ids.add(call_id)

    missing = call_ids_seen - output_call_ids
    if not missing:
        return items

    patched: List[Any] = []
    for item in items:
        patched.append(item)
        if (
            isinstance(item, dict)
            and item.get("type") == "function_call"
            and (item.get("call_id") or item.get("id")) in missing
        ):
            call_id = item.get("call_id") or item.get("id")
            patched.append({
                "type": "function_call_output",
                "call_id": call_id,
                "output": "",
            })
    return patched
