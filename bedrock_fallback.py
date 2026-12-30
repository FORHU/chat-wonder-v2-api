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
changes, because Bedrock names its models differently: each OpenAI model falls back to the same
model on Bedrock (gpt-6.1-terra -> global.openai.gpt-6.1-terra; see BUILTIN_MODEL_MAP), and the
older OpenAI models that Bedrock does not carry fall back to the nearest one it does.

Hooked in at the two places every OpenAI chat call already goes through:
llm_usage._CompletionsProxy.create (Chat Completions) and legal_responses_chain.create_response
(Responses API), plus trace_locale's translation of the reasoning pane, which calls the raw SDK
client and so bypasses the first.

Configuration (environment):

    AWS_BEARER_TOKEN_BEDROCK           Bedrock API key. Required: unset means no fallback at all.
    BEDROCK_REGION                     Region of the Bedrock project. Default ap-southeast-1.
    BEDROCK_FALLBACK_MODEL             Bedrock model id for any model that has no match in
                                       BUILTIN_MODEL_MAP or BEDROCK_FALLBACK_MODEL_MAP, and the
                                       second try when Bedrock refuses a matched model.
                                       Default global.openai.gpt-6.2-astra.
    BEDROCK_FALLBACK_MODEL_MAP         Optional JSON object, OpenAI model id -> Bedrock model id.
                                       Adds to BUILTIN_MODEL_MAP and wins over it, e.g.
                                       {"gpt-4o": "global.openai.gpt-6-luna"}.
    BEDROCK_FALLBACK_BASE_URL          Optional full base URL, overriding the one built from
                                       BEDROCK_REGION.
    BEDROCK_FALLBACK_COOLDOWN_SECONDS  After OpenAI reports no credits, calls go straight to Bedrock
                                       for this many seconds instead of asking OpenAI first each
                                       time. Default 300. 0 = always try OpenAI first.
    BEDROCK_FALLBACK_ENABLED           Set to false to switch the fallback off without removing
                                       the key.
    BEDROCK_FALLBACK_FORCE             For testing only: true sends every call straight to Bedrock,
                                       as if OpenAI were out of credits. Default off.

Not covered: image edits (Bedrock has no equivalent of that OpenAI endpoint) and the opt-in
Decisions API prefetch. They fail as they do today when OpenAI is out of credits. Audio
transcription has no Bedrock equivalent either: audio_transcription uses Amazon Transcribe as its
backup instead, on this module's switch.

Usage from a fallback call is recorded like any other call, under the model name
"bedrock/<bedrock model id>", so the usage ledger shows which provider answered.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from typing import Any, Iterable, Iterator, Optional

log = logging.getLogger(__name__)

DEFAULT_REGION = "ap-southeast-1"
DEFAULT_MODEL = "global.openai.gpt-6.2-astra"
MODEL_PREFIX = "bedrock/"

# Every OpenAI chat model chat-wonder-v2-api or ilovelawyer-api asks for, mapped to the closest
# model Bedrock serves on bedrock-runtime through a global cross-Region profile (reachable from
# ap-southeast-1). GPT-5.6 and GPT-6.x have an identical twin on Bedrock. gpt-4o / gpt-4.1 /
# gpt-4 / gpt-3.5 are not on Bedrock: the "mini" and 3.5 ones go to GPT-5.6 Luna (OpenAI's fast,
# low-cost tier), the full-size ones to GPT-5.6 Terra (its balanced mid tier).
# A dated snapshot ("gpt-5.6-luna-2026-09-01") is looked up without its date.
_TWINS = ("gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol", "gpt-6-luna", "gpt-6-sol", "gpt-6-astra",
          "gpt-6.1-terra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.3-astra")
BUILTIN_MODEL_MAP = {
    **{model: f"global.openai.{model}" for model in _TWINS},
    "gpt-4o-mini": "global.openai.gpt-5.6-luna",
    "gpt-4.1-mini": "global.openai.gpt-5.6-luna",
    "gpt-4.1-nano": "global.openai.gpt-5.6-luna",
    "gpt-3.5-turbo": "global.openai.gpt-5.6-luna",
    "gpt-4o": "global.openai.gpt-5.6-terra",
    "gpt-4.1": "global.openai.gpt-5.6-terra",
    "gpt-4": "global.openai.gpt-5.6-terra",
    "gpt-4-turbo": "global.openai.gpt-5.6-terra",
}

# OpenAI error codes that mean "this account cannot pay for calls", as opposed to "slow down".
_OUT_OF_CREDIT_CODES = frozenset({"insufficient_quota"})
# The older wording ("You exceeded your current quota, ...") and the one OpenAI sends once an
# account's prepaid credits are gone ("You have no credits remaining. Add credits to ...").
_OUT_OF_CREDIT_TEXTS = ("exceeded your current quota", "no credits remaining")

# Responses API events that come before any output. An out-of-credits error that arrives after
# only these has produced nothing the caller could have shown, so the call can still go to
# Bedrock (see first_events_or_fall_back).
_LEAD_EVENT_TYPES = frozenset({"response.created", "response.queued", "response.in_progress"})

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
# reasoning_effort stays: model_registry.shape_chat_args sets it to "none" for models that 400
# on Chat Completions with tools when it is absent. store stays so every Responses attempt keeps
# store=False (legal_responses_chain.create_response).
_MINIMAL_CHAT_KEYS = ("model", "messages", "tools", "tool_choice", "stream", "stream_options",
                      "max_completion_tokens", "max_tokens", "response_format", "reasoning_effort",
                      "timeout")
_MINIMAL_RESPONSES_KEYS = ("model", "input", "instructions", "tools", "tool_choice", "stream",
                           "max_output_tokens", "text", "store", "timeout")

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


_SNAPSHOT_DATE = re.compile(r"-\d{4}-\d{2}-\d{2}$")


def default_model() -> str:
    return (os.getenv("BEDROCK_FALLBACK_MODEL") or "").strip() or DEFAULT_MODEL


def bedrock_model(openai_model: Optional[str]) -> str:
    """The Bedrock model id that stands in for `openai_model`: BEDROCK_FALLBACK_MODEL_MAP, then
    BUILTIN_MODEL_MAP (each with and without a snapshot date), then BEDROCK_FALLBACK_MODEL."""
    name = (openai_model or "").strip().lower()
    undated = _SNAPSHOT_DATE.sub("", name)
    for table in (_model_map(), BUILTIN_MODEL_MAP):
        for key in (name, undated):
            if key and table.get(key):
                return table[key]
    return default_model()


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

            client = OpenAI(api_key=key[0], base_url=key[1])
            # The SDK fills these from OPENAI_ORG_ID / OPENAI_PROJECT_ID, which belong to the
            # OpenAI account. Sent to Bedrock as OpenAI-Organization / OpenAI-Project headers,
            # they name an organization and project Bedrock doesn't have, so leave them off.
            client.organization = None
            client.project = None
            _client = client
            _client_key = key
            log.info("Bedrock fallback client for %s, API key ending %s", key[1], key[0][-4:])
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
    """OpenAI's 'no credits left' error: code insufficient_quota, or its message's wording.
    A plain rate limit (code rate_limit_exceeded, or none) returns False.

    Raised two ways. When OpenAI refuses the request, it is an HTTP 429 (RateLimitError). When
    it accepts a streamed request and then reports the error as the stream's first event, the
    SDK raises a plain openai.APIError, which carries no HTTP status. Any other HTTP status is
    not this error."""
    status = _status(error)
    if status is not None and status != 429:
        return False
    body = _get(error, "body")
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    codes = {_get(error, "code"), _get(error, "type"), _get(body, "code"), _get(body, "type")}
    if codes & _OUT_OF_CREDIT_CODES:
        return True
    message = str(_get(body, "message") or _get(error, "message") or error or "").lower()
    return any(text in message for text in _OUT_OF_CREDIT_TEXTS)


def _failed_out_of_credits(event: Any) -> bool:
    """A Responses API `response.failed` event whose error is OpenAI's no-credits error."""
    if _get(event, "type") != "response.failed":
        return False
    error = _get(_get(event, "response"), "error")
    if error is None:
        return False
    codes = {_get(error, "code"), _get(error, "type")}
    if codes & _OUT_OF_CREDIT_CODES:
        return True
    message = str(_get(error, "message") or "").lower()
    return any(text in message for text in _OUT_OF_CREDIT_TEXTS)


class _OutOfCreditsEvent(Exception):
    """A response.failed event for no credits, raised so it takes the same path as the error."""


def first_events_or_fall_back(client: Any, stream: Iterable, fallback) -> Iterator:
    """`stream`, unless OpenAI reports it is out of credits before the stream has produced
    anything: then `fallback()`, the same call on Bedrock.

    A streamed request can be accepted and only then fail: OpenAI sends the no-credits error as
    the stream's first event (the SDK raises it on the first read), after at most the Responses
    API's lead events (response.created, response.in_progress). create() never sees that error,
    so without this the turn fails although Bedrock is set up. Reads the stream up to its first
    event that is not a lead event; an out-of-credits error up to there goes to Bedrock (and starts
    the cooldown, as any fallback does). An error after that, or any other error, is raised as
    before: by then the caller may already have shown part of the answer."""
    iterator = iter(stream)
    held = []
    try:
        while True:
            try:
                event = next(iterator)
            except StopIteration:
                return iter(held)
            if _failed_out_of_credits(event):
                raise _OutOfCreditsEvent(str(_get(_get(_get(event, "response"), "error"), "message") or ""))
            held.append(event)
            if _get(event, "type") not in _LEAD_EVENT_TYPES:
                break
    except _OutOfCreditsEvent:
        if not (enabled() and is_openai_client(client)):
            return _resume(held + [event], iterator)
        _start_cooldown()
        _close(stream)
        return fallback()
    except Exception as error:
        if not should_fall_back(client, error):
            raise
        _close(stream)
        return fallback()
    return _resume(held, iterator)


def _resume(held: list, iterator: Iterator) -> Iterator:
    yield from held
    yield from iterator


def _close(stream: Any) -> None:
    close = _get(stream, "close")
    if callable(close):
        try:
            close()
        except Exception:
            pass


def is_openai_client(client: Any) -> bool:
    """False for clients pointed at DeepSeek or at Bedrock itself."""
    url = str(_get(client, "base_url") or "").lower()
    return not any(host in url for host in _NOT_OPENAI_HOSTS)


def forced() -> bool:
    """BEDROCK_FALLBACK_FORCE: for testing, act as if OpenAI were out of credits."""
    return (os.getenv("BEDROCK_FALLBACK_FORCE") or "").strip().lower() in ("1", "true", "yes", "on")


def should_skip_openai(client: Any) -> bool:
    """True while OpenAI is known to be out of credits (or BEDROCK_FALLBACK_FORCE is on): go
    straight to Bedrock."""
    if not (enabled() and is_openai_client(client)):
        return False
    return forced() or time.monotonic() < _openai_out_until


def should_fall_back(client: Any, error: BaseException) -> bool:
    """True when `error` from `client` means OpenAI is out of credits and Bedrock is set up.
    Starts the cooldown as a side effect."""
    if not (enabled() and is_openai_client(client) and is_out_of_credits(error)):
        return False
    _start_cooldown()
    return True


def _start_cooldown() -> None:
    global _openai_out_until
    seconds = _cooldown_seconds()
    if seconds > 0:
        _openai_out_until = time.monotonic() + seconds
    log.warning("[bedrock-fallback] OpenAI reports no credits left; using Bedrock%s",
                f" for the next {int(seconds)}s" if seconds > 0 else "")


# ---------------------------------------------------------------------------
# Request shaping
# ---------------------------------------------------------------------------

def _shape(openai_args: dict) -> dict:
    args = {k: v for k, v in openai_args.items() if k not in _DROP_ALWAYS}
    args["model"] = bedrock_model(openai_args.get("model"))
    return args


_PROFILE_PREFIX = re.compile(r"^(?:[a-z-]+\.)?openai\.")


def openai_name(bedrock_model_id: str) -> str:
    """"global.openai.gpt-5.6-terra" -> "gpt-5.6-terra", the name model_registry knows."""
    return _PROFILE_PREFIX.sub("", (bedrock_model_id or "").strip().lower())


def _shape_for_model(args: dict) -> dict:
    """model_registry.shape_chat_args for the Bedrock model's OpenAI name: max_tokens becomes
    max_completion_tokens, temperature goes, and reasoning_effort="none" is set with tools, as the
    model needs."""
    import model_registry
    return model_registry.shape_chat_args(openai_name(args.get("model")), args)


def chat_args(openai_args: dict) -> dict:
    """OpenAI Chat Completions kwargs -> the same call for Bedrock. stream_options is passed on
    as given: llm_usage only swallows the trailing usage-only chunk when it asked for one.
    A call from an older model with no twin on Bedrock (gpt-4o, gpt-4.1, gpt-3.5) did no
    reasoning, so it gets reasoning_effort="none": its small max_tokens budgets are then spent on
    the answer, not on reasoning."""
    import model_registry
    args = _shape(openai_args)
    asked = _SNAPSHOT_DATE.sub("", (openai_args.get("model") or "").strip().lower())
    legacy = asked in BUILTIN_MODEL_MAP and asked not in _TWINS
    # A model that rejects "none" with tools attached (model_registry's
    # tools_require_responses_api_unconditionally) is left to its own default.
    refuses_none = args.get("tools") and model_registry.model_spec(
        openai_name(args["model"])).tools_require_responses_api_unconditionally
    if legacy and "reasoning_effort" not in args and not refuses_none:
        args["reasoning_effort"] = "none"
    return _shape_for_model(args)


def responses_args(openai_args: dict) -> dict:
    """OpenAI Responses kwargs -> the same call for Bedrock."""
    return _shape(openai_args)


def minimal_args(args: dict, *, responses: bool) -> dict:
    keys = _MINIMAL_RESPONSES_KEYS if responses else _MINIMAL_CHAT_KEYS
    return {k: args[k] for k in keys if k in args}


_REFUSED = (400, 403, 404, 422)


def call_with_retry(create, args: dict, *, responses: bool):
    """create(**args). If Bedrock refuses the request (400/403/404/422), try again with only the
    basic fields, in case an optional one is not supported there; if that is refused too and the
    model was a matched twin, try once more on BEDROCK_FALLBACK_MODEL, in case the twin is not
    enabled on the account or in the region. At most three requests; the last error is raised.
    Returns (result, the model id that answered)."""
    attempts = [args]
    minimal = minimal_args(args, responses=responses)
    if minimal != args:
        attempts.append(minimal)
    if args.get("model") != default_model():
        retry = {**minimal, "model": default_model()}
        attempts.append(retry if responses else _shape_for_model(retry))
    for number, attempt in enumerate(attempts, 1):
        try:
            return create(**attempt), attempt.get("model")
        except Exception as error:
            if _status(error) not in _REFUSED or number == len(attempts):
                raise
            log.warning("[bedrock-fallback] Bedrock refused %s (%s); trying again with %s",
                        attempt.get("model"), error, "basic fields only"
                        if attempts[number]["model"] == attempt.get("model") else attempts[number]["model"])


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
    result, model = call_with_retry(get_client().chat.completions.create, args, responses=False)
    name = label(model)
    if args.get("stream"):
        return relabel_chunks(result, name)
    return relabel_result(result, name)
