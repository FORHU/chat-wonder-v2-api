# -*- coding: utf-8 -*-
"""Amazon Bedrock as a backup for OpenAI when the OpenAI account runs out of credits.

When an OpenAI call fails with HTTP 429 and the error code `insufficient_quota` (what OpenAI sends
once the account's credits or budget are used up), the same request is sent to an OpenAI model
hosted on Amazon Bedrock instead. An ordinary 429 rate limit is NOT a fallback reason: the OpenAI
SDK keeps retrying those itself, exactly as before.

Bedrock serves OpenAI's GPT models on an OpenAI-compatible endpoint
(https://bedrock-runtime.<region>.amazonaws.com/openai/v1) that takes both the Chat Completions
and the Responses API, authenticated with a Bedrock API key sent as the bearer token. So the
fallback is just a second `openai.OpenAI` client with that base URL: tool calls, streaming and
JSON mode come back in the same shapes the rest of this app already reads. Only the model id
changes, because Bedrock names its models differently (global.openai.gpt-6.2-astra, ...).

Hooked in at the two places every OpenAI chat call already goes through:
llm_usage._CompletionsProxy.create (Chat Completions) and legal_responses_chain.create_response
(Responses API).

Configuration (environment):

    AWS_BEARER_TOKEN_BEDROCK           Bedrock API key. Required: unset means no fallback at all.
    BEDROCK_REGION                     Region of the Bedrock project. Default ap-southeast-1.
    BEDROCK_FALLBACK_MODEL             Bedrock model id for fallback calls.
                                       Default global.openai.gpt-6.2-astra.
    BEDROCK_FALLBACK_MODEL_MAP         Optional JSON object, OpenAI model id -> Bedrock model id, for
                                       models that should fall back to a specific twin, e.g.
                                       {"gpt-6.1-terra": "global.openai.gpt-6.1-terra"}.
                                       Models not listed use BEDROCK_FALLBACK_MODEL.
    BEDROCK_FALLBACK_BASE_URL          Optional full base URL, overriding the one built from
                                       BEDROCK_REGION.
    BEDROCK_FALLBACK_COOLDOWN_SECONDS  After OpenAI reports no credits, calls go straight to Bedrock
                                       for this many seconds instead of asking OpenAI first each
                                       time. Default 300. 0 = always try OpenAI first.
    BEDROCK_FALLBACK_ENABLED           Set to false to switch the fallback off without removing
                                       the key.

Not covered: image edits and audio transcription (Bedrock has no equivalent of those OpenAI
endpoints) and the opt-in Decisions API prefetch. They fail as they do today when OpenAI is out of
credits.

Usage from a fallback call is recorded like any other call, under the model name
"bedrock/<bedrock model id>", so the usage ledger shows which provider answered.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Iterable, Iterator, Optional

log = logging.getLogger(__name__)

DEFAULT_REGION = "ap-southeast-1"
DEFAULT_MODEL = "global.openai.gpt-6.2-astra"
MODEL_PREFIX = "bedrock/"

# OpenAI error codes that mean "this account cannot pay for calls", as opposed to "slow down".
_OUT_OF_CREDIT_CODES = frozenset({"insufficient_quota"})
_OUT_OF_CREDIT_TEXT = "exceeded your current quota"

# Clients pointed at these hosts are never redirected: DeepSeek has its own credits and errors,
# and a Bedrock client is already the fallback.
_NOT_OPENAI_HOSTS = ("deepseek.com", "amazonaws.com", "api.aws")

# Dropped from every fallback call. The first group are OpenAI-account features (stored
# completions, OpenAI service tiers, prompt-cache keys, end-user ids, DeepSeek's extra_body).
# The second are sampling knobs that OpenAI's reasoning models -- which is what Bedrock serves
# here -- reject outright; app code sets them for older OpenAI models such as gpt-4o-mini.
_DROP_ALWAYS = (
    "store", "metadata", "service_tier", "user", "safety_identifier", "prompt_cache_key",
    "prompt_cache_retention", "prediction", "extra_body", "extra_headers", "extra_query",
    "temperature", "top_p", "presence_penalty", "frequency_penalty", "logit_bias",
    "logprobs", "top_logprobs", "seed", "n",
)
# What is kept for the one retry after Bedrock rejects a request as malformed (HTTP 400).
_MINIMAL_CHAT_KEYS = ("model", "messages", "tools", "tool_choice", "stream", "stream_options",
                      "max_completion_tokens", "max_tokens", "response_format", "timeout")
_MINIMAL_RESPONSES_KEYS = ("model", "input", "instructions", "tools", "tool_choice", "stream",
                           "max_output_tokens", "text", "timeout")

_lock = threading.Lock()
_client = None
_client_key: Optional[tuple] = None
_openai_out_until = 0.0


class BedrockFallbackError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _key() -> str:
    return (os.getenv("AWS_BEARER_TOKEN_BEDROCK") or "").strip()


def base_url() -> str:
    explicit = (os.getenv("BEDROCK_FALLBACK_BASE_URL") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    region = (os.getenv("BEDROCK_REGION") or "").strip() or DEFAULT_REGION
    return f"https://bedrock-runtime.{region}.amazonaws.com/openai/v1"


def enabled() -> bool:
    """True when a Bedrock API key is set and the fallback has not been switched off."""
    switch = (os.getenv("BEDROCK_FALLBACK_ENABLED") or "").strip().lower()
    if switch in ("0", "false", "no", "off"):
        return False
    return bool(_key())


def _model_map() -> dict:
    raw = (os.getenv("BEDROCK_FALLBACK_MODEL_MAP") or "").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        log.warning("[bedrock-fallback] BEDROCK_FALLBACK_MODEL_MAP is not valid JSON; ignored")
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k).strip().lower(): str(v).strip() for k, v in data.items() if str(v).strip()}


def bedrock_model(openai_model: Optional[str]) -> str:
    """The Bedrock model id that stands in for `openai_model`."""
    mapped = _model_map().get((openai_model or "").strip().lower())
    return mapped or (os.getenv("BEDROCK_FALLBACK_MODEL") or "").strip() or DEFAULT_MODEL


def _cooldown_seconds() -> float:
    try:
        return max(0.0, float(os.getenv("BEDROCK_FALLBACK_COOLDOWN_SECONDS", "300")))
    except ValueError:
        return 300.0


def get_client():
    """The Bedrock client: the OpenAI SDK pointed at Bedrock, built once per key and URL."""
    global _client, _client_key
    key = (_key(), base_url())
    if not key[0]:
        raise BedrockFallbackError("Bedrock fallback is not configured (AWS_BEARER_TOKEN_BEDROCK is unset).")
    with _lock:
        if _client is None or _client_key != key:
            from openai import OpenAI

            _client = OpenAI(api_key=key[0], base_url=key[1])
            _client_key = key
        return _client


def reset() -> None:
    """Forget the cached client and any cooldown. For tests and key rotation."""
    global _client, _client_key, _openai_out_until
    with _lock:
        _client = None
        _client_key = None
        _openai_out_until = 0.0


# ---------------------------------------------------------------------------
# When to fall back
# ---------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _status(error: BaseException) -> Any:
    status = _get(error, "status_code")
    return status if status is not None else _get(_get(error, "response"), "status_code")


def is_out_of_credits(error: BaseException) -> bool:
    """OpenAI's 'no credits left' error: HTTP 429 with code insufficient_quota.
    A plain rate limit (code rate_limit_exceeded, or none) returns False."""
    if _status(error) != 429:
        return False
    body = _get(error, "body")
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    codes = {_get(error, "code"), _get(error, "type"), _get(body, "code"), _get(body, "type")}
    if codes & _OUT_OF_CREDIT_CODES:
        return True
    message = str(_get(body, "message") or _get(error, "message") or error or "")
    return _OUT_OF_CREDIT_TEXT in message.lower()


def is_openai_client(client: Any) -> bool:
    """False for clients pointed at DeepSeek or at Bedrock itself."""
    url = str(_get(client, "base_url") or "").lower()
    return not any(host in url for host in _NOT_OPENAI_HOSTS)


def should_skip_openai(client: Any) -> bool:
    """True while OpenAI is known to be out of credits: go straight to Bedrock."""
    return enabled() and is_openai_client(client) and time.monotonic() < _openai_out_until


def should_fall_back(client: Any, error: BaseException) -> bool:
    """True when `error` from `client` means OpenAI is out of credits and Bedrock is set up.
    Starts the cooldown as a side effect."""
    global _openai_out_until
    if not (enabled() and is_openai_client(client) and is_out_of_credits(error)):
        return False
    seconds = _cooldown_seconds()
    if seconds > 0:
        _openai_out_until = time.monotonic() + seconds
    log.warning("[bedrock-fallback] OpenAI reports no credits left; using Bedrock%s",
                f" for the next {int(seconds)}s" if seconds > 0 else "")
    return True


# ---------------------------------------------------------------------------
# Request shaping
# ---------------------------------------------------------------------------

def _shape(openai_args: dict) -> dict:
    args = {k: v for k, v in openai_args.items() if k not in _DROP_ALWAYS}
    args["model"] = bedrock_model(openai_args.get("model"))
    return args


def chat_args(openai_args: dict) -> dict:
    """OpenAI Chat Completions kwargs -> the same call for Bedrock. stream_options is passed on
    as given: llm_usage only swallows the trailing usage-only chunk when it asked for one."""
    return _shape(openai_args)


def responses_args(openai_args: dict) -> dict:
    """OpenAI Responses kwargs -> the same call for Bedrock."""
    return _shape(openai_args)


def minimal_args(args: dict, *, responses: bool) -> dict:
    keys = _MINIMAL_RESPONSES_KEYS if responses else _MINIMAL_CHAT_KEYS
    return {k: args[k] for k in keys if k in args}


def call_with_retry(create, args: dict, *, responses: bool):
    """create(**args); if Bedrock rejects the request (400/422), retry once with only the basic
    fields, in case one of the optional ones is not supported there."""
    try:
        return create(**args)
    except Exception as error:
        minimal = minimal_args(args, responses=responses)
        if _status(error) not in (400, 422) or minimal == args:
            raise
        log.warning("[bedrock-fallback] Bedrock rejected the request (%s); retrying with the basic fields only",
                    error)
        return create(**minimal)


def label(bedrock_model_id: str) -> str:
    return MODEL_PREFIX + bedrock_model_id


def _relabel(obj: Any, name: str) -> None:
    try:
        if obj is not None:
            obj.model = name
    except Exception:
        pass


def relabel_result(result: Any, name: str) -> Any:
    """Set the model field of a non-streamed result to `name` ("bedrock/<id>")."""
    _relabel(result, name)
    return result


def relabel_chunks(stream: Iterable, name: str) -> Iterator:
    """Chat Completions stream with every chunk's model set to `name`."""
    for chunk in stream:
        _relabel(chunk, name)
        yield chunk


def relabel_events(stream: Iterable, name: str) -> Iterator:
    """Responses stream with the final response's model set to `name`."""
    for event in stream:
        _relabel(_get(event, "response"), name)
        yield event


# ---------------------------------------------------------------------------
# The two calls
# ---------------------------------------------------------------------------

def chat_create(openai_args: dict):
    """One Chat Completions call on Bedrock, standing in for the OpenAI call `openai_args`.
    Returns what the OpenAI SDK returns: a completion, or an iterator of chunks when streaming."""
    args = chat_args(openai_args)
    name = label(args["model"])
    result = call_with_retry(get_client().chat.completions.create, args, responses=False)
    if args.get("stream"):
        return relabel_chunks(result, name)
    return relabel_result(result, name)
