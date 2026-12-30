# -*- coding: utf-8 -*-
"""The OpenAI prompt-cache key of the turn in progress.

OpenAI caches a prompt's opening tokens on the server that last served them, and spreads
requests over servers by a hash of that opening. ilovelawyer-api's Legal Terminal sends eight or
so pane calls for one case at once, each opening with the same system prompt and case documents;
with no key they land on different servers and most of them pay for the whole prompt again.
prompt_cache_key keeps calls that share it together, so they can reuse one cached opening.

The caller sends the key on the turn (ChatRequest.prompt_cache_key, e.g. "case:<case id>"); it
is bound here for the turn's length, like llm_usage's TurnUsage, and added to the OpenAI calls
that turn makes. DeepSeek does not take the field. The Amazon Bedrock fallback drops it
(bedrock_fallback._DROP_ALWAYS), so a Bedrock call never sees it.
"""

import re
from contextvars import ContextVar
from typing import Optional

import model_registry

# OpenAI's limit on the field is 64 characters. Only a plain id-like key is accepted: it is sent
# to OpenAI, so anything that could carry case text is refused rather than passed on.
_MAX_LEN = 64
_SAFE = re.compile(r"^[A-Za-z0-9:_.\-]{1,64}$")

_KEY: ContextVar[Optional[str]] = ContextVar("prompt_cache_key", default=None)


def clean(key) -> Optional[str]:
    """The key as sent, if it is a short id-like string; None otherwise."""
    if not isinstance(key, str):
        return None
    key = key.strip()[:_MAX_LEN]
    return key if _SAFE.match(key) else None


def bind(key) -> None:
    """Sets the key for the turn now starting (None clears a key a previous turn left)."""
    _KEY.set(clean(key))


def current() -> Optional[str]:
    return _KEY.get()


def apply(model, args: dict) -> dict:
    """Adds the turn's key to an OpenAI call's kwargs; leaves a DeepSeek call, or one that already
    names a key, as it is."""
    key = _KEY.get()
    if key and "prompt_cache_key" not in args and not model_registry.is_deepseek_model(model or ""):
        args["prompt_cache_key"] = key
    return args
