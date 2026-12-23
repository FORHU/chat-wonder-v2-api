"""Read the lawyer API's site and audience policy. Never retain expired approvals on error."""
import json
import logging
import os
import threading
import time
import urllib.request

FALLBACK = "gpt-5.6-luna"
OPENAI = frozenset({
    FALLBACK, "gpt-6-luna", "gpt-5.6-terra", "gpt-6.1-terra", "gpt-6-astra",
    "gpt-5.6-sol", "gpt-6-sol", "gpt-6.1-sol",
    # The video model. Video analysis never reads this policy (video_analysis.VIDEO_MODEL is a
    # hard constant); listing it lets ilovelawyer-admin approve it for chat like any other model.
    "gpt-6.3-astra",
})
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
            approved = CATALOG.intersection(models)
            if row["tenant"] == "PH":
                # A pre-notice API can still return a legacy DeepSeek pin during a rolling upgrade.
                active = {n.get("model") for n in row.get("deepSeekNotices", [])
                          if isinstance(n, dict) and n.get("audience") == audience and n.get("active") is True}
                approved = approved.intersection(OPENAI | active)
            result[row["tenant"], audience] = approved
    return result


def allowed(site, audience, *, fresh=False):
    global _snapshot, _expires
    if not site or not audience:
        return OPENAI
    if fresh:
        # A provider approval may be withdrawn at any time. Never route PH data to
        # DeepSeek based on an old positive cached decision or a failed refresh.
        try:
            return _fetch().get((site, audience), OPENAI)
        except (OSError, ValueError, TypeError, KeyError):
            logging.warning("AI model policy unavailable; using OpenAI defaults")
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
