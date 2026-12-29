# -*- coding: utf-8 -*-
"""The customer-facing trace (the AI Reasoning pane) in the reader's language.

Every `summary` a broadcast_trace caller writes is English prose, and some of it is only partly
ours: tool descriptions from the manifest, the model's own REASON line, a tool result's summary.
ilovelawyer-api already tells us which language the reader's UI is in (`analysis_language`, the
same value the reasoning explanation and decision records follow), so for a session whose
analysis language is not English each summary is translated before it leaves the server.

Translation must never hold up an answer or reorder the pane, so it runs off the turn's thread:
a session's events queue up in order, one worker per session translates whatever is waiting in a
single batched call, and emits each event in its original order. Lines already translated (most
of them are fixed sentences) come from a cache with no call at all. If a translation fails or
times out the English summary goes out unchanged: a trace explains an answer, it is never a
reason to drop a step.

The turn handlers call flush() before they send their final frame, because ilovelawyer-api stops
listening a moment after the turn ends and would otherwise miss the last few steps.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import threading
from collections import OrderedDict, deque
from typing import Callable, Optional

#: Languages a summary is translated into. English is the source language, so it is never listed:
#: an English (or unknown) analysis language leaves the trace exactly as it was.
LANGUAGE_NAMES = {"ko": "Korean", "tl": "Tagalog (Filipino)"}

#: Event types a customer can see (the_server._USER_TRACE_TYPES). Only these are translated; the
#: rest still pass through the session's queue so the developer feed keeps its order.
_USER_TYPES = frozenset({"request", "cognition", "action", "retrieval", "control", "memory", "model"})

TRANSLATE_TIMEOUT_S = float(os.getenv("TRACE_LOCALE_TIMEOUT_SECONDS", "20"))
FLUSH_TIMEOUT_S = float(os.getenv("TRACE_LOCALE_FLUSH_SECONDS", "8"))
MAX_BATCH = int(os.getenv("TRACE_LOCALE_MAX_BATCH", "16"))
_MAX_TEXT_CHARS = 4000
_CACHE_SIZE = 4000


def language_code(state) -> Optional[str]:
    """The code a session's trace is translated into, or None to leave it in English.

    Same precedence as the post-answer analysis (the_server._analysis_language_name): the caller's
    analysis_language (the reader's UI language), else its reply_language. An explicit "en" stops
    the search, so an English UI keeps an English pane even when the message was typed in Korean."""
    for attr in ("analysis_language", "reply_language"):
        code = (getattr(state, attr, None) or "").strip().lower().split("-")[0]
        if code == "fil":
            code = "tl"
        if code == "en":
            return None
        if code in LANGUAGE_NAMES:
            return code
    return None


def _already_in(language: str, text: str) -> bool:
    """True when the line is already mostly in the target script, e.g. a Korean user's question
    echoed back. Only Korean has a script of its own to test for."""
    if language != "ko":
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return True
    hangul = sum(1 for ch in letters if "\uac00" <= ch <= "\ud7a3" or "\u1100" <= ch <= "\u11ff" or "\u3130" <= ch <= "\u318f")
    # High bar: a step that only quotes a Korean question inside English prose still needs translating.
    return hangul / len(letters) > 0.85


_SYSTEM_PROMPT = (
    "You translate the status lines of an AI legal assistant's step-by-step reasoning log, which a "
    "non-lawyer reads while the assistant works. Translate every item into {language}, naturally and "
    "plainly, the way a careful assistant would describe its own steps.\n"
    "Rules:\n"
    "- Return ONLY a JSON object {{\"translations\": [...]}} with exactly one string per input item, "
    "in the same order.\n"
    "- Keep tool and function identifiers (snake_case names such as 'search_korean_law') exactly as "
    "written, including their quotes.\n"
    "- Keep case numbers, statute and article numbers, URLs, model names, numbers and line breaks.\n"
    "- Keep text that is already in {language} unchanged.\n"
    "- Do not add, drop or explain anything."
)


def _create_with_fallback(client, args: dict):
    """client.chat.completions.create, or the same call on Amazon Bedrock when OpenAI is out of
    credits (bedrock_fallback), so the pane stays in the reader's language during an outage.
    `client` here is the raw SDK client (with_options above skips llm_usage's proxy), so the
    fallback is applied here; as before, translation calls are not added to the turn's usage."""
    try:
        import bedrock_fallback
    except Exception:  # pragma: no cover - module missing only in stripped-down tests
        return client.chat.completions.create(**args)
    if bedrock_fallback.should_skip_openai(client):
        return bedrock_fallback.chat_create(args)
    try:
        return client.chat.completions.create(**args)
    except Exception as error:
        if not bedrock_fallback.should_fall_back(client, error):
            raise
        return bedrock_fallback.chat_create(args)


def make_openai_translator(model_getter: Callable[[], str]):
    """A translate(texts, language_name, client) for the shared OpenAI client. The model is read
    at call time (TRACE_LOCALE_MODEL, else the server's chat model), so a restart-free env change
    in tests or deploys is picked up."""

    def translate(texts: list[str], language_name: str, client) -> list[str]:
        if client is None:
            raise RuntimeError("no OpenAI client on this session")
        model = os.getenv("TRACE_LOCALE_MODEL") or model_getter()
        try:
            import model_registry  # local: keeps this module importable on its own in tests
            client = model_registry.get_client(model, client)
            shape = model_registry.shape_chat_args
        except Exception:  # pragma: no cover - registry missing only in stripped-down tests
            shape = lambda _m, a: a  # noqa: E731
        if hasattr(client, "with_options"):
            client = client.with_options(timeout=TRANSLATE_TIMEOUT_S)
        args = shape(model, {
            "model": model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT.format(language=language_name)},
                {"role": "user", "content": json.dumps({"items": texts}, ensure_ascii=False)},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        })
        completion = _create_with_fallback(client, args)
        raw = completion.choices[0].message.content or ""
        out = json.loads(raw).get("translations")
        if not isinstance(out, list) or len(out) != len(texts) or not all(isinstance(t, str) and t.strip() for t in out):
            raise ValueError("translation came back with the wrong shape")
        return out

    return translate


class TraceLocalizer:
    """Per-session ordered translation of trace events. Thread-safe; never raises into callers.

    `emit(payload_json)` puts one finished event on the trace queues. `translate(texts, language,
    client)` returns the translations in order, or raises (the English then goes out)."""

    def __init__(self, translate, emit, *, max_batch: int = MAX_BATCH, cache_size: int = _CACHE_SIZE):
        self._translate = translate
        self._emit = emit
        self._max_batch = max(1, max_batch)
        self._cache_size = cache_size
        self._cache: "OrderedDict[tuple[str, str], str]" = OrderedDict()
        self._cond = threading.Condition()
        self._pending: dict[str, deque] = {}
        self._busy: set[str] = set()

    # -- cache ---------------------------------------------------------------------------------

    def _cached(self, language: str, text: str) -> Optional[str]:
        key = (language, text)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _remember(self, language: str, text: str, translated: str) -> None:
        self._cache[(language, text)] = translated
        self._cache.move_to_end((language, text))
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    # -- queue ---------------------------------------------------------------------------------

    def submit(self, session_id: str, event: dict, language: str, client) -> None:
        """Queue one event (the broadcast_trace payload as a dict) for `session_id`. It is emitted
        after every event submitted before it for the same session, with its summary translated
        into `language` when it is a customer-facing one."""
        item = (event, language, client, contextvars.copy_context())
        with self._cond:
            self._pending.setdefault(session_id, deque()).append(item)
            if session_id in self._busy:
                return
            self._busy.add(session_id)
        threading.Thread(target=self._run, args=(session_id,), name=f"trace-locale-{session_id[:8]}", daemon=True).start()

    def flush(self, session_id: str, timeout: float = FLUSH_TIMEOUT_S) -> bool:
        """Wait until every event queued for `session_id` has been emitted. False on timeout (the
        events still go out, just after the caller has moved on)."""
        with self._cond:
            return self._cond.wait_for(lambda: session_id not in self._busy, timeout=timeout)

    def pending(self, session_id: str) -> int:
        with self._cond:
            return len(self._pending.get(session_id) or ())

    def _run(self, session_id: str) -> None:
        while True:
            with self._cond:
                queue = self._pending.get(session_id)
                if not queue:
                    self._pending.pop(session_id, None)
                    self._busy.discard(session_id)
                    self._cond.notify_all()
                    return
                batch = [queue.popleft() for _ in range(min(self._max_batch, len(queue)))]
            try:
                self._process(batch)
            except Exception as e:  # never lose the batch: emit whatever is left in English
                logging.warning("trace_locale: batch failed for session=%s: %s", session_id, e)
                for event, *_ in batch:
                    if not event.pop("_emitted", False):
                        self._safe_emit(event)

    def _process(self, batch: list) -> None:
        # Group the texts still to translate by language, de-duplicated, keeping first-seen order.
        todo: dict[str, list[str]] = {}
        for event, language, _client, _ctx in batch:
            text = self._source_text(event)
            if text is None or self._cached(language, text) is not None:
                continue
            if _already_in(language, text):
                self._remember(language, text, text)
                continue
            texts = todo.setdefault(language, [])
            if text not in texts:
                texts.append(text)

        for language, texts in todo.items():
            # The newest item's context: its turn is the one whose usage the call is billed to.
            _, _, client, ctx = next(item for item in reversed(batch) if item[1] == language)
            try:
                translated = ctx.run(self._translate, texts, LANGUAGE_NAMES[language], client)
            except Exception as e:
                logging.warning("trace_locale: %d line(s) left in English (%s): %s", len(texts), language, e)
                continue
            for src, dst in zip(texts, translated):
                self._remember(language, src, dst.strip())

        for event, language, _client, _ctx in batch:
            text = self._source_text(event)
            if text is not None:
                translated = self._cached(language, text)
                if translated is not None and translated != event["summary"]:
                    event["summary_en"] = event["summary"]
                    event["summary"] = translated
                event["summary_language"] = language if translated is not None else "en"
            self._safe_emit(event)
            event["_emitted"] = True

    @staticmethod
    def _source_text(event: dict) -> Optional[str]:
        summary = event.get("summary")
        if not summary or event.get("type") not in _USER_TYPES:
            return None
        return summary[:_MAX_TEXT_CHARS]

    def _safe_emit(self, event: dict) -> None:
        payload = {k: v for k, v in event.items() if not k.startswith("_")}
        try:
            self._emit(json.dumps(payload, ensure_ascii=False))
        except Exception as e:
            logging.warning("trace_locale: emit failed: %s", e)


# --- Step labels -------------------------------------------------------------------------------
# The short "[TRACE]" labels the chat shows while an answer is being written ("Running get case
# document", "Reading law text: 제3조") are built in the_server._trace_label_for_call and never
# pass through the summary translator above, so a Korean reader saw them in English. They are
# fixed phrases, so they are mapped here without a model call; the part after the colon (the
# query, the law, the file) is kept as it is. A label not listed stays English.

_KO_PREFIXES = {
    "Knowledge Search": "지식 검색",
    "Legislation Search": "법령 검색",
    "Case Law Search": "판례 검색",
    "Fetching case": "사건 가져오는 중",
    "Researching": "조사 중",
    "Looking up Korean law": "한국 법령 확인 중",
    "Korean Law Search": "한국 법령 검색",
    "Korean Legal Research": "한국 법률 조사",
    "Reading law text": "법령 본문 읽는 중",
    "Fetching annex": "별표 가져오는 중",
    "Ordinance Radar": "자치법규 검색",
    "Decision Search": "판례·결정례 검색",
    "Fetching decision": "판례·결정례 가져오는 중",
    "Reading": "읽는 중",
    "Analyzing": "분석 중",
    "Resolving citation": "인용 확인 중",
}

_KO_EXACT = {
    "Checking specialized legal tools": "전문 법률 도구 확인 중",
    "Checking legal reference tools": "법률 참고 도구 확인 중",
    "Formatting citation": "인용 형식 정리 중",
    "Parsing citations": "인용 분석 중",
    "Fetching citation network": "인용 관계 가져오는 중",
    "Verifying citations": "인용 검증 중",
    # analyze_document / analyze_document_kr with no file name.
    "Reading document": "문서 읽는 중",
    "Analyzing document": "문서 분석 중",
    "Fetching legislation section": "조항 가져오는 중",
}

# Tools that only reach the "Running <tool name>" fallback, by that name with spaces.
_KO_RUNNING = {
    "get case document": "사건 문서 읽는 중",
    "search case documents": "사건 문서 검색 중",
    "list case documents": "사건 문서 목록 확인 중",
    "get case context": "사건 정보 확인 중",
    "search knowledge base": "지식 기반 검색 중",
}


def step_label(label: str, language: Optional[str]) -> str:
    """`label` for a reader in `language` ("ko" maps to Korean; anything else is unchanged)."""
    if language != "ko" or not label:
        return label
    if label in _KO_EXACT:
        return _KO_EXACT[label]
    if label.startswith("Verifying citations (") and label.endswith(")"):
        return f"인용 검증 중 {label[len('Verifying citations '):]}"
    if label.startswith("Running "):
        name = label[len("Running "):]
        return _KO_RUNNING.get(name.lower(), f"도구 실행 중: {name}")
    if label.startswith("Drafting "):
        return f"작성 중: {label[len('Drafting '):]}"
    if label.startswith("Fetching section "):
        return f"조항 가져오는 중: {label[len('Fetching section '):]}"
    head, sep, rest = label.partition(": ")
    if head in _KO_PREFIXES:
        return f"{_KO_PREFIXES[head]}: {rest}" if sep else _KO_PREFIXES[head]
    if not sep and label in _KO_PREFIXES:
        return _KO_PREFIXES[label]
    return label
