# -*- coding: utf-8 -*-
"""Minimal multi-vendor dispatch for the Chat Completions loop.

Scope, deliberately: just what getting DeepSeek to actually work needs today
— which client a model id should use, and the one vendor-specific request
shape DeepSeek needs that GPT doesn't. This grows into the fuller per-tool/
per-persona registry later; not that yet.
"""

from __future__ import annotations

import os
import re
import logging
import ai_model_policy

from llm_usage import make_openai_client
from routing_overrides import current_routing_tenant, current_routing_audience

_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_deepseek_client = None

# ALLOWLIST, not a denylist: an unknown model id gets no logprobs rather than risking a 400 from
# a provider that rejects the parameter. gpt-5.6-luna/terra (Responses API, no logprobs support)
# and deepseek-reasoner (hard error on logprobs, per DeepSeek's own docs) must never be added
# here — see confidence.py's module docstring for why this gap is the premise of that module,
# not a bug to work around.
_LOGPROB_CAPABLE_PREFIXES = ("gpt-4o", "gpt-4.1", "deepseek-chat")
# "auto" (the generic fallback persona used for untagged chat on every tenant) does NOT belong
# here -- it is not Korean-specific, and was only added by a since-reverted misreading of what
# "auto" means. KR and UK are blocked outright below via `site`, independent of persona.
_DEEPSEEK_BLOCKED_PERSONAS = frozenset({"intake_kr", "legal_kr"})
_DEEPSEEK_ID = re.compile(r"(?:^|[/:])deepseek(?:[-/:.]|$)", re.IGNORECASE)


def is_deepseek_model(model: str) -> bool:
    return isinstance(model, str) and _DEEPSEEK_ID.search(model.strip()) is not None


def model_permitted(persona: str | None, model: str) -> bool:
    site = current_routing_tenant()
    if is_deepseek_model(model) and (persona in _DEEPSEEK_BLOCKED_PERSONAS or site in ("KR", "UK")):
        return False
    return model in ai_model_policy.allowed(site, current_routing_audience(),
                                           fresh=site == "PH" and is_deepseek_model(model))


def resolve_model(persona, model):
    if model_permitted(persona, model):
        return model
    logging.warning("policy_blocked tenant=%s persona=%s", current_routing_tenant(), persona)
    return ai_model_policy.FALLBACK


def supports_logprobs(model: str) -> bool:
    """Whether `model` can be asked for `logprobs`/`top_logprobs` on the Chat Completions API
    without erroring. Used by the_server.py's perform_chat to decide whether to request
    telemetry, and by shape_chat_args below as a defensive strip for any model that slips
    through regardless."""
    m = (model or "").strip().lower()
    return any(m.startswith(p) for p in _LOGPROB_CAPABLE_PREFIXES)


def logprob_capable_prefixes() -> tuple:
    """Public read of the allowlist, for /version to advertise which models can show real
    entropy — callers outside this module should use this rather than reaching into
    _LOGPROB_CAPABLE_PREFIXES directly."""
    return _LOGPROB_CAPABLE_PREFIXES


def requires_responses_api(model: str, *, tools_attached: bool) -> bool:
    """True if this call must go through /v1/responses regardless of which persona chose
    `model` -- i.e. `model`'s ModelSpec says Chat Completions can never carry tools for it
    (tools_require_responses_api_unconditionally), and this call actually has tools attached.
    Scoped to exactly that field: models with only requires_responses_api_with_reasoning_tools
    are unaffected here -- shape_chat_args' reasoning_effort="none" fallback already makes them
    safe on Chat Completions, so a persona-name-based router staying on Chat Completions for
    those is not a bug this function should flag."""
    if not tools_attached:
        return False
    return model_spec(model).tools_require_responses_api_unconditionally


class DeepSeekBlockedError(RuntimeError):
    pass


def get_client(model: str, fallback_client, *, persona: str | None = None):
    """fallback_client is state.openai_client, reused as-is for every OpenAI
    model id (same credentials/usage-tracking as today, zero behavior change).
    Only a deepseek-* model id gets routed to a separate client, built once
    and cached, so repeated calls don't re-authenticate."""
    if not model_permitted(persona, model):
        raise DeepSeekBlockedError("Model is unavailable under the current provider policy.")
    if not is_deepseek_model(model):
        return fallback_client
    global _deepseek_client
    if _deepseek_client is None:
        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "model_registry: DEEPSEEK_API_KEY is not set; cannot call a deepseek-* model."
            )
        _deepseek_client = make_openai_client(api_key=api_key, base_url=_DEEPSEEK_BASE_URL)
    return _deepseek_client


class ModelSpec:
    """A model's known constraints beyond vendor dispatch (is_deepseek_model/get_client/
    shape_chat_args above). CW-6/CW-7's model_router.py (not built yet) needs this to decide
    whether a Decisions-API-nominated model can actually serve a given call shape before
    switching to it. the_server.py's _legal_model_override/_intake_model_override already
    encode the same constraints correctly for today's personas via env vars; this does not
    replace that, it's the generic lookup a router needs where that persona-specific
    special-casing isn't available.

    Two fields are conditional on request shape, not absolute properties of the model --
    read the field's own meaning, not just its name:

    - requires_responses_api_with_reasoning_tools: confirmed live (the exact error the_server.py
      documents) that this model 400s on /v1/chat/completions when a request carries BOTH
      function tools AND a real (non-"none") reasoning_effort ("Function tools with
      reasoning_effort are not supported ... To use function tools, use /v1/responses or set
      reasoning_effort to 'none'."). True means exactly that combination needs /v1/responses --
      tools alone, or reasoning_effort alone, are both fine on Chat Completions.
    - supports_temperature_on_responses: confirmed live that gpt-5.6-terra 400s on `temperature`
      over /v1/responses ("Unsupported parameter: 'temperature' is not supported with this
      model."), but accepts it on Chat Completions -- False here is scoped to the Responses API
      specifically, not a blanket "this model has no temperature."
    - supports_reasoning_effort: whether the model accepts `reasoning_effort` at all. DeepSeek
      models never do (shape_chat_args above already strips it unconditionally); most GPT-5.x+
      models do.
    - uses_max_completion_tokens and supports_temperature_on_chat: Chat Completions
      capabilities for models that reject the legacy cap or custom sampling temperature.
    - tools_require_responses_api_unconditionally: confirmed live that this model also rejects
      reasoning_effort="none" as an invalid enum value ("Supported values are: 'low', 'medium',
      'high', and 'xhigh'"), so shape_chat_args' tools -> reasoning_effort="none" fallback cannot
      rescue it -- Chat Completions is impossible for this model the instant tools are attached,
      under every reasoning_effort setting. Implies requires_responses_api_with_reasoning_tools is
      also True; this field exists only to say the usual fallback does not apply. Use
      model_registry.requires_responses_api(model, tools_attached=...) rather than reading this
      field directly.
    """

    def __init__(
        self,
        *,
        requires_responses_api_with_reasoning_tools: bool = False,
        tools_require_responses_api_unconditionally: bool = False,
        supports_temperature_on_responses: bool = True,
        supports_reasoning_effort: bool = True,
        uses_max_completion_tokens: bool = False,
        supports_temperature_on_chat: bool = True,
    ):
        self.requires_responses_api_with_reasoning_tools = requires_responses_api_with_reasoning_tools
        self.tools_require_responses_api_unconditionally = tools_require_responses_api_unconditionally
        self.supports_temperature_on_responses = supports_temperature_on_responses
        self.supports_reasoning_effort = supports_reasoning_effort
        self.uses_max_completion_tokens = uses_max_completion_tokens
        self.supports_temperature_on_chat = supports_temperature_on_chat


_DEFAULT_MODEL_SPEC = ModelSpec()

# Only a model with a confirmed-live quirk gets its own entry; everything else is
# _DEFAULT_MODEL_SPEC (no known constraints beyond the vendor-level ones above).
_MODEL_SPECS = {
    "gpt-5.6-luna": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
    ),
    "gpt-5.6-terra": ModelSpec(requires_responses_api_with_reasoning_tools=True, supports_temperature_on_responses=False),
    # gpt-6-luna, gpt-6-sol, gpt-6.1-terra: confirmed live (2026-12-11) -- all three 400 identically
    # to gpt-5.6-luna/terra on tools+reasoning_effort over Chat Completions ("Function tools with
    # reasoning_effort are not supported ... To use function tools, use /v1/responses or set
    # reasoning_effort to 'none'"), and additionally (unlike either 5.6 model) reject any non-default
    # temperature on BOTH Chat Completions and Responses, and reject max_tokens outright on Chat
    # Completions ("Unsupported parameter: 'max_tokens' ... Use 'max_completion_tokens' instead").
    "gpt-6-luna": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    "gpt-6-sol": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    "gpt-6.1-terra": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    # gpt-5.6-sol, gpt-6-sol, gpt-6.1-sol: confirmed live (2026-12-11), same shape as the three
    # entries above -- tools+reasoning_effort 400s on Chat Completions, temperature is rejected
    # outright on both Chat Completions and Responses, max_tokens is rejected in favor of
    # max_completion_tokens. gpt-6.1-sol additionally sets tools_require_responses_api_unconditionally
    # below: it rejects reasoning_effort="none" too, so the usual fallback can't rescue it.
    "gpt-5.6-sol": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    "gpt-6-sol": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    "gpt-6.1-sol": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        tools_require_responses_api_unconditionally=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    # gpt-6-astra: confirmed live (2026-12-11), same shape as the entries above -- tools+
    # reasoning_effort 400s on Chat Completions, temperature is rejected outright on both Chat
    # Completions and Responses, max_tokens is rejected in favor of max_completion_tokens. Also
    # sets tools_require_responses_api_unconditionally: rejects reasoning_effort="none" too, so
    # the usual fallback can't rescue it.
    "gpt-6-astra": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        tools_require_responses_api_unconditionally=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    # gpt-6.3-astra: the video model (video_analysis.py calls it directly, on /v1/responses, with
    # no temperature and no token cap). NOT yet confirmed live: given gpt-6-astra's shape until
    # Step 0's live call (video analysis plan) says otherwise.
    "gpt-6.3-astra": ModelSpec(
        requires_responses_api_with_reasoning_tools=True,
        tools_require_responses_api_unconditionally=True,
        uses_max_completion_tokens=True,
        supports_temperature_on_chat=False,
        supports_temperature_on_responses=False,
    ),
    "deepseek-chat": ModelSpec(supports_reasoning_effort=False),
    "deepseek-reasoner": ModelSpec(supports_reasoning_effort=False),
}


def model_spec(model: str) -> ModelSpec:
    """Case-insensitive, exact-match lookup. An unknown model id gets _DEFAULT_MODEL_SPEC --
    the safe assumption is "no known quirks", not "inherits some other model's constraints"."""
    return _MODEL_SPECS.get((model or "").strip().lower(), _DEFAULT_MODEL_SPEC)


def shape_chat_args(model: str, args: dict) -> dict:
    """Adjusts a Chat Completions args dict for the vendor `model` belongs to.

    DeepSeek's v4-pro/flash models default to thinking mode (enabled, effort
    "high") — per DeepSeek's own docs, once a request carries `tools`, every
    prior turn's `reasoning_content` must be echoed back on the next request
    or multi-turn tool calling breaks. This loop's message-building has no
    such round-trip, so force non-thinking mode instead: one-shot
    content/tool_calls per turn, the same shape GPT already runs in, and the
    documented, supported way to get that from DeepSeek
    (extra_body={"thinking": {"type": "disabled"}}).

    `reasoning_effort` is dropped for DeepSeek models in that case: it only
    controls thinking *effort*, not whether thinking happens, and is
    meaningless once thinking is off.

    Also strips `logprobs`/`top_logprobs` for any model outside supports_logprobs' allowlist —
    a defensive belt-and-suspenders check: perform_chat only sets them when supports_logprobs()
    already agreed, but this guarantees a stray flag can never 400 a real turn regardless of how
    it got into `args`.

    Confirmed live: a requires_responses_api_with_reasoning_tools model (gpt-5.6-luna/terra)
    400s on Chat Completions with tools attached and `reasoning_effort` simply *absent* from
    the request, not just when it's a real value -- omitting the key is not the same as "none"
    to this model; it must be sent as the literal string "none". Every caller upstream (auto
    persona's model-policy fallback among them) only sets `reasoning_effort` when it has a real
    value, so this is the one place that can guarantee the key is always explicit before the
    call goes out.
    """
    if not supports_logprobs(model):
        args.pop("logprobs", None)
        args.pop("top_logprobs", None)
    spec = model_spec(model)
    if spec.requires_responses_api_with_reasoning_tools and args.get("tools") and "reasoning_effort" not in args:
        args["reasoning_effort"] = "none"
    if spec.uses_max_completion_tokens and "max_tokens" in args:
        limit = args.pop("max_tokens")
        args["max_completion_tokens"] = min(limit, args.get("max_completion_tokens", limit))
    if not spec.supports_temperature_on_chat:
        args.pop("temperature", None)
    if not is_deepseek_model(model):
        return args
    args.pop("reasoning_effort", None)
    extra_body = dict(args.get("extra_body") or {})
    extra_body["thinking"] = {"type": "disabled"}
    args["extra_body"] = extra_body
    return args
