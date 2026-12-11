"""Authenticated lawyer tier and per-provider-call accounting for one API action."""
import base64
import hashlib
import hmac
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from contextvars import ContextVar
from dataclasses import dataclass

import model_registry
import routing_overrides

_MODELS = {
    "gpt-5.6-terra", "gpt-6-luna", "gpt-6.1-terra", "gpt-6-astra", "gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol",
    "deepseek-chat", "deepseek-reasoner",
}
_PERSONAS = {"PH": "legal", "UK": "legal_uk", "KR": "legal_kr"}


class TierRoutingError(RuntimeError):
    """Public error messages deliberately omit credentials and matter content."""


@dataclass(frozen=True)
class Tier:
    token: str
    tenant: str
    model: str
    expires: int


_tier = ContextVar("lawyer_tier", default=None)
_tools = ContextVar("tier_tools", default=frozenset())


def bind(header):
    _tier.set(None)
    _tools.set(frozenset())
    if header is None:
        return
    key = os.getenv("CHAT_WONDER_API_KEY")
    if not key or not os.getenv("ILOVELAWYER_API_BASE"):
        raise TierRoutingError("Tier billing is unavailable.")
    try:
        if not isinstance(header, str) or len(header) > 4096:
            raise ValueError()
        encoded, signature = header.split(".")
        expected = hmac.digest(key.encode(), encoded.encode("ascii"), hashlib.sha256).hex()
        if not hmac.compare_digest(signature, expected):
            raise ValueError()
        payload = json.loads(base64.b64decode(encoded + "=" * (-len(encoded) % 4),
                                              altchars=b"-_", validate=True))
        site, model, exp = payload["tenant"], payload["model"], payload["exp"]
        now = int(time.time())
        if not (
            type(payload["v"]) is int and payload["v"] == 1
            and site in _PERSONAS and site == routing_overrides.current_routing_tenant()
            and model in _MODELS and model_registry.model_permitted(_PERSONAS[site], model)
            and type(exp) is int and now < exp <= now + 900
            and all(isinstance(payload[k], str) and payload[k] for k in ("actionId", "planId", "feature"))
        ):
            raise ValueError()
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError):
        raise TierRoutingError("Invalid or expired lawyer tier routing claim.") from None
    _tier.set(Tier(header, site, model, exp))


def selected(persona):
    tier = _tier.get()
    if tier:
        if persona != _PERSONAS[tier.tenant] or int(time.time()) >= tier.expires:
            raise TierRoutingError("This action cannot use the selected lawyer tier.")
        return tier.model
    return None


def active():
    return _tier.get() is not None


def bind_legal_tools(persona, tools):
    if selected(persona):
        _tools.set(frozenset(t["function"]["name"] for t in tools or []))


def check_tool(name):
    if active() and name not in _tools.get():
        raise TierRoutingError("This tool is unavailable for the selected legal persona.")


def text_completion(client, **args):
    """Text-only legal artifacts and summaries share the parent turn's model and budget."""
    tier = _tier.get()
    model = args.get("model")
    tenant = routing_overrides.current_routing_tenant()
    if tier:
        model = selected(_PERSONAS[tier.tenant])
        client = model_registry.get_client(model, client, persona=_PERSONAS[tier.tenant])
        args["model"] = model
    elif tenant:
        model = model_registry.resolve_model(None, model)
        client = model_registry.get_client(model, client)
        args["model"] = model
    spec = model_registry.model_spec(model)
    if tier or tenant or spec.uses_max_completion_tokens or not spec.supports_temperature_on_chat:
        args = model_registry.shape_chat_args(model, args)
    return client.chat.completions.create(**args)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _callback(tier, operation, body):
    base = os.environ["ILOVELAWYER_API_BASE"].rstrip("/")
    request = urllib.request.Request(
        f"{base}/api/tier-model-budget/{operation}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": os.environ["CHAT_WONDER_API_KEY"],
                 "x-routing-tier": tier.token}, method="POST")
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect()).open(request, timeout=8) as response:
            return json.load(response)
    except (OSError, ValueError) as error:
        raise TierRoutingError("Lawyer AI usage could not be authorized or reconciled.") from error


def _bounded_input(args):
    """Conservative text-token bound, including chat framing, tools and injected results.

    Text BPE tokens cannot outnumber UTF-8 bytes. Remote media and server-side
    history references have no size bound in this request, so reject those shapes.
    """
    forbidden = {"image_url", "file_id", "file_url", "file_data", "audio", "previous_response_id",
                 "conversation", "extra_headers", "extra_query"}
    rich_types = {"input_image", "input_audio", "input_file", "item_reference", "web_search_preview",
                  "web_search", "file_search", "code_interpreter", "computer_use_preview"}
    def validate(value):
        if isinstance(value, dict):
            kind = value.get("type")
            if forbidden.intersection(value) or (isinstance(kind, str) and kind in rich_types):
                raise TierRoutingError("This provider input cannot be bounded for tier billing.")
            for item in value.values():
                validate(item)
        elif isinstance(value, list):
            for item in value:
                validate(item)
    validate(args)
    for tool in args.get("tools", []):
        if tool.get("type") != "function":
            raise TierRoutingError("Unmetered provider tools are unavailable for tier routing.")
    return 256 + len(json.dumps(args, ensure_ascii=True).encode())


def _value(obj, key, default=None):
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)


@dataclass
class ProviderCall:
    tier: Tier
    call_id: str
    settled: bool = False

    def settle(self, usage, provider_model=None):
        if self.settled or usage is None:
            return
        inputs = _value(usage, "input_tokens", _value(usage, "prompt_tokens"))
        outputs = _value(usage, "output_tokens", _value(usage, "completion_tokens"))
        details = _value(usage, "input_tokens_details") or _value(usage, "prompt_tokens_details")
        cached = _value(details, "cached_tokens", _value(usage, "prompt_cache_hit_tokens", 0))
        if any(type(i) is not int or i < 0 for i in (inputs, outputs, cached)) or cached > inputs:
            return  # Keep the authorization reserved when the provider supplies incomplete usage.
        body = {"callId": self.call_id, "model": self.tier.model,
                "inputTokens": inputs, "cachedInputTokens": cached, "outputTokens": outputs}
        if isinstance(provider_model, str) and re.fullmatch(r"[a-zA-Z0-9_./:-]{1,80}", provider_model):
            body["providerModel"] = provider_model
        _callback(self.tier, "settle", body)
        self.settled = True


def authorize(args, *, responses):
    """Called immediately before the SDK create call. Applies its authorized output cap."""
    tier = _tier.get()
    if not tier:
        return None
    if selected(_PERSONAS[tier.tenant]) != args.get("model") or not model_registry.model_permitted(
        _PERSONAS[tier.tenant], tier.model
    ):
        raise TierRoutingError("The requested provider step is incompatible with the selected tier model.")
    if args.get("n", 1) != 1 or (args.get("extra_body") or {}) not in ({}, {"thinking": {"type": "disabled"}}):
        raise TierRoutingError("This provider request cannot be bounded for tier billing.")
    if responses and model_registry.is_deepseek_model(tier.model):
        raise TierRoutingError("The tier model does not support the Responses API.")
    output_key = ("max_output_tokens" if responses else
                  "max_tokens" if model_registry.is_deepseek_model(tier.model) else "max_completion_tokens")
    limits = [args.pop(k) for k in ("max_output_tokens", "max_tokens", "max_completion_tokens") if k in args]
    if any(type(limit) is not int or limit <= 0 for limit in limits):
        raise TierRoutingError("Invalid output token budget.")
    requested = min(limits + [4096])
    call = ProviderCall(tier, str(uuid.uuid4()))
    reply = _callback(tier, "authorize", {"callId": call.call_id, "model": tier.model,
                                         "inputTokens": _bounded_input(args), "maxOutputTokens": requested})
    cap = reply.get("maxOutputTokens") if isinstance(reply, dict) else None
    if type(cap) is not int or not 0 < cap <= requested:
        raise TierRoutingError("The remaining lawyer AI budget cannot fund this call.")
    args[output_key] = cap
    return call
