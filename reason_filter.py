"""Streaming filter for the internal `REASON: ...` note the model writes before a tool call.

The streaming loops in the_server.py and legal_responses_chain.py only looked for REASON: on
the first line of each model call. The model doesn't always put it there: on PH dev
(Dec 2026) a drafting turn wrote a visible sentence, then a line break, then the REASON note,
and that second line went straight to the client. This filter sits on every later chunk of
the stream and drops `REASON:` and the rest of its line wherever it starts, holding back only
the few characters that could be the start of the word, so text still streams as it arrives.
"""

from __future__ import annotations

from typing import Optional

MARK = "REASON:"


class ReasonLineFilter:
    def __init__(self) -> None:
        self._hold = ""
        self._dropping = False
        self._line_has_text = False
        self._reason_parts: list = []
        self.reason: Optional[str] = None

    def feed(self, text: str) -> str:
        data = self._hold + (text or "")
        self._hold = ""
        out: list = []
        i = 0
        while i < len(data):
            if self._dropping:
                nl = data.find("\n", i)
                if nl == -1:
                    self._reason_parts.append(data[i:])
                    return "".join(out)
                self._reason_parts.append(data[i:nl])
                self._end_reason()
                self._dropping = False
                # Keep the line break only if real text came before REASON: on that line,
                # so a REASON line of its own leaves no blank line behind.
                if self._line_has_text:
                    out.append("\n")
                self._line_has_text = False
                i = nl + 1
                continue
            pos = data.find(MARK, i)
            if pos != -1:
                self._emit(data[i:pos], out)
                self._dropping = True
                i = pos + len(MARK)
                continue
            tail = data[i:]
            keep = _partial_mark_suffix(tail)
            self._emit(tail[: len(tail) - keep], out)
            self._hold = tail[len(tail) - keep:]
            break
        return "".join(out)

    def flush(self) -> str:
        """End of one model call: a REASON note still open is dropped, held text is released."""
        if self._dropping:
            self._end_reason()
            self._dropping = False
            self._hold = ""
            return ""
        held, self._hold = self._hold, ""
        return held

    def _emit(self, chunk: str, out: list) -> None:
        if not chunk:
            return
        out.append(chunk)
        last_nl = chunk.rfind("\n")
        tail = chunk[last_nl + 1:] if last_nl != -1 else chunk
        if last_nl != -1:
            self._line_has_text = bool(tail.strip())
        elif tail.strip():
            self._line_has_text = True

    def _end_reason(self) -> None:
        note = "".join(self._reason_parts).strip()
        self._reason_parts = []
        if note and self.reason is None:
            self.reason = note


def _partial_mark_suffix(text: str) -> int:
    """Length of the longest end of `text` that is a start of MARK (and not all of it)."""
    for k in range(min(len(MARK) - 1, len(text)), 0, -1):
        if text.endswith(MARK[:k]):
            return k
    return 0
