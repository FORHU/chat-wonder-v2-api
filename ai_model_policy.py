"""Read the lawyer API's site and audience policy. Never retain expired approvals on error."""
import json
import logging
import os
import threading
import time
import urllib.request

FALLBACK = "gpt-5.6-luna"
OPENAI = frozenset({FALLBACK, "gpt-6-luna", "gpt-5.6-terra"})
CATALOG = OPENAI | {"deepseek-chat", "deepseek-reasoner"}
_lock = threading.Lock()
_expires = 0.0
_snapshot = {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _fetch():
    base = os.environ["ILOVELAWYER_API_BASE"].rstrip("/")
    request = urllib.request.Request(f"{base}/api/ai-model-policy",
                                     headers={"x-api-key": os.environ["CHAT_WONDER_API_KEY"]})
    with urllib.request.build_opener(_NoRedirect).open(request, timeout=2) as response:
        policies = json.load(response)["policies"]
    result = {}
    for row in policies:
        for audience in ("clients", "lawyers"):
            models = row[audience]
            if not isinstance(models, list) or FALLBACK not in models:
                raise ValueError("Invalid model policy")
            result[row["tenant"], audience] = CATALOG.intersection(models)
    return result


def allowed(site, audience):
    global _snapshot, _expires
    if not site or not audience:
        return OPENAI
    with _lock:
        if time.monotonic() >= _expires:
            try:
                _snapshot = _fetch()
            except (OSError, ValueError, TypeError, KeyError):
                logging.warning("AI model policy unavailable; using OpenAI defaults")
                _snapshot = {}
            _expires = time.monotonic() + 30
        return _snapshot.get((site, audience), OPENAI)
