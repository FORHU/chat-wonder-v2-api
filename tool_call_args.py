# -*- coding: utf-8 -*-
"""Building and reading a model's tool-call arguments, shared by the chat loops in the_server.py.

Two ways a call's arguments used to reach a tool as {} (PH dev, Jan 2, on the Bedrock backup: every
juris.ph search answered "query is required" although the model had search terms):

* The Chat Completions streaming loops kept one buffer and appended every `delta.tool_calls[0]`
  piece to it. A model that answers with two calls at once (some ignore parallel_tool_calls=False)
  sends pieces for index 0 and index 1, so the buffer became '{"query": "a"}{"query": "b"}'.
* That string is not JSON, so execute_function_call's json.loads failed and silently fell back to
  {}. Nothing was logged.

accumulate_tool_call_delta now keeps only the first call's pieces, and parse_tool_arguments reads
the first complete JSON object when more follow, and logs whenever arguments can't be read.
"""

from __future__ import annotations

import json
import logging

log = logging.getLogger(__name__)

_decoder = json.JSONDecoder()


def accumulate_tool_call_delta(function_call: dict, tool_calls) -> None:
    """Adds one streamed delta's tool-call pieces to function_call ({"name", "arguments"}).

    Only the first call (the first index seen) is built; pieces of any other call in the same
    reply are dropped, with one log line, because the loop acts on one call per turn.
    """
    for tc in tool_calls or []:
        index = getattr(tc, "index", None)
        if index is None:
            index = 0
        if function_call.get("_index") is None:
            function_call["_index"] = index
        if index != function_call["_index"]:
            if not function_call.get("_extra_logged"):
                function_call["_extra_logged"] = True
                log.warning(
                    "Tool call: model sent more than one call in one reply; using only the first name=%s",
                    function_call.get("name"),
                )
            continue
        fn = getattr(tc, "function", None)
        if fn is None:
            continue
        if getattr(fn, "name", None):
            function_call["name"] = fn.name
        if getattr(fn, "arguments", None):
            function_call["arguments"] = (function_call.get("arguments") or "") + fn.arguments


def parse_tool_arguments(name, raw) -> dict:
    """The call's arguments as a dict. Reads the first JSON object when more text follows it, and
    returns {} (logged) when nothing can be read."""
    if isinstance(raw, dict):
        return raw
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        value = json.loads(text)
    except ValueError:
        try:
            value, end = _decoder.raw_decode(text)
        except ValueError:
            log.warning("Tool call: arguments are not JSON name=%s chars=%d", name, len(text))
            return {}
        log.warning(
            "Tool call: arguments had extra text after the first object, used the first name=%s chars=%d first=%d",
            name, len(text), end,
        )
    if not isinstance(value, dict):
        log.warning("Tool call: arguments are not an object name=%s type=%s", name, type(value).__name__)
        return {}
    return value


def clear_tool_call_state(function_call: dict) -> None:
    """Drops accumulate_tool_call_delta's bookkeeping keys once a reply has streamed, so only
    "name" and "arguments" travel on with the call."""
    function_call.pop("_index", None)
    function_call.pop("_extra_logged", None)
