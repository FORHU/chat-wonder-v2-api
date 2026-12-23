# -*- coding: utf-8 -*-
"""Video analysis on gpt-6.3-astra (ilovelawyer video analysis plan).

ilovelawyer-api cuts each case video into parts of about 4 minutes with AWS Elemental MediaConvert,
which saves every part's still frames (2 a second) and its sound in S3. This module is the only
code that talks to gpt-6.3-astra about video:

- analyze_segment: one part, through the Responses API's video_read tool in client mode. The model
  asks for the time ranges it wants to see; for each, this module asks ilovelawyer-api's media
  route for presigned links to those frames and the part's sound, downloads them and hands them
  back as data URLs. Only the frames and sound the model asks for reach OpenAI.
- final_analysis: one analysis of the whole video from every part's timeline, the transcript and
  the case, with a second look at each key moment and a check that every timestamp is supported.
- pick_segments: for the chat tool, the parts a follow-up question is about (bm25).

chat-wonder holds no video and has no AWS access: frames and sound reach it only as presigned links
from ilovelawyer-api, the same way every file in ilovelawyer is handed out. Nothing is written to
disk, and no video is decoded here.

Requests are stateless at OpenAI (store=False), so case evidence isn't kept there between calls.

Billing (what ilovelawyer-api records, see its chat-wonder-video.ts):
- `usage` holds the calls the user is charged for; `uncharged_usage` holds only the calls made
  for an attempt whose output was empty or cut off and was retried. The two never overlap.
- Each request is added with long_context set, so a call whose own input passed 272,000 tokens
  is priced at the long-context rate and every other call at the standard rate.
- A request answered from an earlier result (the same idempotency_key) makes no calls and
  reports no usage.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional

import llm_usage

# A hard constant, like DECISIONS_MODEL in decisions_research.py: never resolved through
# model_registry.resolve_model() (which would swap in the policy fallback) or any persona or
# router override. Only gpt-6.3-astra reads video.
VIDEO_MODEL = "gpt-6.3-astra"
# OpenAI bills a request whose input passes this many tokens at the long-context rate, whole.
LONG_CONTEXT_INPUT_TOKENS = 272_000


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name) or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name) or default)
    except ValueError:
        return default


# Retries inside one request (429, 5xx, timeouts, an empty or cut-off output): at most this many
# attempts, within this many seconds; then retry_later goes back to ilovelawyer-api, which
# re-queues the video with its own longer delays.
VIDEO_RETRY_MAX = _env_int("VIDEO_RETRY_MAX", 4)
VIDEO_RETRY_MAX_S = _env_float("VIDEO_RETRY_MAX_S", 240)
# Frames handed to the model in one request, across all its reads. Once spent, reads get a note
# asking the model to finish. About 400 tokens a frame at 768x432: 720 frames is about 290k
# tokens over a whole request, and Step 0's measurements tune it.
VIDEO_READ_MAX_FRAMES_PER_CALL = _env_int("VIDEO_READ_MAX_FRAMES_PER_CALL", 720)
# Round trips (model asks to read, we answer) in one request before the model is asked to finish.
VIDEO_MAX_READ_ROUNDS = _env_int("VIDEO_MAX_READ_ROUNDS", 16)
VIDEO_REASONING_EFFORT = os.getenv("VIDEO_REASONING_EFFORT") or "medium"
# Key moments the final analysis looks at again.
VIDEO_FINAL_SECOND_LOOKS = _env_int("VIDEO_FINAL_SECOND_LOOKS", 5)
# Timeline text one final-analysis call takes before the timelines are grouped into chapters.
VIDEO_FINAL_TIMELINE_CHARS = _env_int("VIDEO_FINAL_TIMELINE_CHARS", 300_000)
# A closer look inside a chat turn (analyze_case_video) gives up after this long.
VIDEO_CHAT_TIMEOUT_S = _env_float("VIDEO_CHAT_TIMEOUT_S", 90)
# The type of the M4A sound MediaConvert saves, as a data URL.
VIDEO_AUDIO_MIME = os.getenv("VIDEO_AUDIO_MIME") or "audio/mp4"
# A read is given the part's sound only when it starts this close to the part's start, since the
# sound has to start where the read does and it is never cut here.
_AUDIO_START_TOLERANCE_S = 0.5
_HTTP_TIMEOUT_S = 30

_logger = logging.getLogger("video_analysis")


class BadOutput(Exception):
    """The model's answer was empty or cut off: retried, and not charged to the user."""


class PermanentFailure(Exception):
    """Retrying can't help (no access to the model, a request OpenAI refuses)."""


class RetryLater(Exception):
    def __init__(self, message: str, retry_after_s: Optional[float] = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


# ---------------------------------------------------------------------------
# Timestamps
# ---------------------------------------------------------------------------

def clock(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


_BRACKET_TIME = re.compile(r"\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.\d+)?\]")


def shift_timestamps(text: str, start_sec: float) -> str:
    """The model writes every time in the clip as [hh:mm:ss] from the clip's start. Moves them to
    the full video's time. On-screen clock times are written without brackets and stay as they are."""
    if not start_sec:
        return _BRACKET_TIME.sub(lambda m: f"[{clock(_seconds(m))}]", text)
    return _BRACKET_TIME.sub(lambda m: f"[{clock(_seconds(m) + start_sec)}]", text)


def _seconds(m: re.Match) -> int:
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


# ---------------------------------------------------------------------------
# Frames and sound, through ilovelawyer-api's media route
# ---------------------------------------------------------------------------

def _api() -> tuple[str, str]:
    base = (os.getenv("ILOVELAWYER_API_BASE") or "").rstrip("/")
    key = os.getenv("CHAT_WONDER_API_KEY", "")
    if not base or not key:
        raise PermanentFailure("ILOVELAWYER_API_BASE or CHAT_WONDER_API_KEY is not set")
    return base, key


def _http_get_json(url: str, headers: dict) -> dict:
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_bytes(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url), timeout=_HTTP_TIMEOUT_S) as resp:
        return resp.read()


def fetch_media(case_document_id: str, segment_index: int, from_sec: float, to_sec: float) -> dict:
    """GET /api/v1/case-document/:id/video-segments/:index/media?from=&to= (seconds in the full
    video): that range's frames ({atSec, url}) and the part's sound (audioUrl), as presigned links."""
    base, key = _api()
    query = urllib.parse.urlencode({"from": f"{max(0.0, from_sec):.3f}", "to": f"{max(from_sec, to_sec):.3f}"})
    url = (f"{base}/api/v1/case-document/{urllib.parse.quote(str(case_document_id))}"
           f"/video-segments/{int(segment_index)}/media?{query}")
    try:
        return _http_get_json(url, {"x-api-key": key})
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise PermanentFailure("The video part's frames were not found") from e
        raise RetryLater(f"Could not read the video part's frames (HTTP {e.code})") from e
    except Exception as e:  # network
        raise RetryLater(f"Could not read the video part's frames: {e}") from e


def _jpeg_data_url(data: bytes, size: Optional[dict]) -> str:
    """The frame as a JPEG data URL, resized to the size the model asked for (frames are saved at
    up to 720p; a smaller size costs fewer tokens). Resizing a still is not decoding video."""
    width = int((size or {}).get("width") or 0)
    height = int((size or {}).get("height") or 0)
    if width > 0 and height > 0:
        try:
            from PIL import Image

            img = Image.open(io.BytesIO(data))
            if img.size != (width, height):
                img = img.convert("RGB").resize((width, height))
                out = io.BytesIO()
                img.save(out, format="JPEG", quality=85)
                data = out.getvalue()
        except Exception as e:  # keep the original frame rather than lose it
            _logger.warning("video frame resize failed: %s", e)
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


class Clip:
    """One part of a video, as the model sees it: a source of its own, from 0 to its length.
    Times the model asks for are in the part's own seconds; the media route takes the full video's."""

    def __init__(self, media: dict, fetch: Callable[..., dict] = None, get_bytes: Callable[[str], bytes] = None):
        self.case_document_id = str(media["case_document_id"])
        self.segment_index = int(media["segment_index"])
        self.start_sec = float(media["start_sec"])
        self.end_sec = float(media["end_sec"])
        self.frame_count = int(media.get("frame_count") or 0)
        self.fps = float(media.get("fps") or 2)
        self.has_audio = bool(media.get("has_audio"))
        self.video_id = f"seg-{self.segment_index}"
        self._fetch = fetch or fetch_media
        self._get_bytes = get_bytes or _http_get_bytes
        self._audio: Optional[bytes] = None
        self._size: Optional[tuple[int, int]] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    def metadata(self) -> dict:
        width, height = self._frame_size()
        return {
            "duration_seconds": round(self.duration, 3),
            "width": width,
            "height": height,
            "source_fps": self.fps,
            "has_audio": self.has_audio,
        }

    def _frame_size(self) -> tuple[int, int]:
        if self._size is None:
            self._size = (0, 0)
            try:
                media = self._fetch(self.case_document_id, self.segment_index, self.start_sec, self.start_sec + 1)
                frames = media.get("frames") or []
                if frames:
                    from PIL import Image

                    self._size = Image.open(io.BytesIO(self._get_bytes(frames[0]["url"]))).size
            except Exception as e:
                _logger.warning("video frame size unknown: %s", e)
        return self._size

    def read(self, call: dict, frames_left: int, with_audio: bool) -> tuple[Any, int]:
        """Answers one video_read_call: (the output, frames used)."""
        rel_start = max(0.0, float(call.get("start_seconds") or 0))
        rel_end = min(self.duration, float(call.get("end_seconds") or self.duration))
        if rel_end <= rel_start:
            return (f"Nothing to show: this clip runs from 0 to {self.duration:.1f} seconds.", 0)
        modalities = call.get("modalities") or ["frames", "audio"]
        # The part's sound is saved whole and never cut here, so it goes only with a read that
        # starts where the part does (the first read, in practice). The transcript covers speech.
        want_audio = ("audio" in modalities and with_audio and self.has_audio
                      and rel_start <= _AUDIO_START_TOLERANCE_S)
        output: dict = {}
        used = 0
        if "frames" in modalities:
            if frames_left <= 0:
                return ("The frame budget for this request is spent. Finish your answer from what you "
                        "have already seen, and say which moments you could not look at.", 0)
            spec = call.get("frames") or {}
            want_fps = float(spec.get("fps") or self.fps)
            # end_seconds is exclusive.
            media = self._fetch(self.case_document_id, self.segment_index,
                                self.start_sec + rel_start, self.start_sec + rel_end - 0.001)
            picked, last = [], None
            for f in media.get("frames") or []:
                t = round(float(f["atSec"]) - self.start_sec, 3)
                if t < rel_start or t >= rel_end:
                    continue
                if last is not None and want_fps > 0 and t - last < 1.0 / want_fps - 1e-6:
                    continue
                picked.append((t, f["url"]))
                last = t
            picked = picked[:frames_left]
            if picked:
                output["frames"] = [
                    {"timestamp_seconds": t, "image_url": _jpeg_data_url(self._get_bytes(url), spec.get("size"))}
                    for t, url in picked
                ]
            used = len(picked)
            if want_audio:
                self._load_audio(media.get("audioUrl"))
        elif want_audio:
            media = self._fetch(self.case_document_id, self.segment_index, self.start_sec, self.start_sec + 0.5)
            self._load_audio(media.get("audioUrl"))
        if want_audio and self._audio:
            output["audio"] = {"start_seconds": 0,
                               "audio_url": f"data:{VIDEO_AUDIO_MIME};base64," + base64.b64encode(self._audio).decode("ascii")}
        if not output:
            if "frames" not in modalities:
                return ("This clip's sound can only be read from its start (0 seconds); the "
                        "transcript covers what is said.", 0)
            return ("No frames were found in that range.", 0)
        return output, used

    def _load_audio(self, url: Optional[str]) -> None:
        if self._audio is None and url:
            try:
                self._audio = self._get_bytes(url)
            except Exception as e:
                _logger.warning("video sound unavailable: %s", e)


# ---------------------------------------------------------------------------
# Calls to the model
# ---------------------------------------------------------------------------

def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def create_response(client, **kwargs) -> dict:
    """One Responses API request, as plain JSON (the SDK may not know video_read's item types)."""
    raw = client.responses.with_raw_response.create(**kwargs)
    return raw.http_response.json() if hasattr(raw, "http_response") else json.loads(raw.text)


def _record(turn: "llm_usage.TurnUsage", resp: dict) -> None:
    usage = _get(resp, "usage") or {}
    prompt = int(_get(usage, "input_tokens", _get(usage, "prompt_tokens", 0)) or 0)
    turn.add(usage, _get(resp, "model") or VIDEO_MODEL, long_context=prompt > LONG_CONTEXT_INPUT_TOKENS)


def _output_text(resp: dict) -> str:
    if isinstance(resp.get("output_text"), str):
        return resp["output_text"].strip()
    parts = []
    for item in resp.get("output") or []:
        if item.get("type") == "message":
            for c in item.get("content") or []:
                if c.get("type") in ("output_text", "text") and isinstance(c.get("text"), str):
                    parts.append(c["text"])
    return "".join(parts).strip()


def _classify(err: Exception) -> Exception:
    """An OpenAI or network error as RetryLater or PermanentFailure."""
    status = _get(err, "status_code") or _get(_get(err, "response"), "status_code")
    name = type(err).__name__
    message = str(err)
    if name in ("APITimeoutError", "APIConnectionError", "Timeout", "ConnectionError", "TimeoutError"):
        return RetryLater(f"OpenAI did not answer in time: {message}")
    if status == 429 or (isinstance(status, int) and status >= 500):
        retry_after = None
        try:
            headers = _get(_get(err, "response"), "headers") or {}
            retry_after = float(headers.get("retry-after")) if headers.get("retry-after") else None
        except Exception:
            retry_after = None
        return RetryLater(f"OpenAI answered {status}: {message}", retry_after)
    if status in (401, 403, 404):
        return PermanentFailure(f"No access to {VIDEO_MODEL} ({status}): {message}")
    if status == 400:
        return PermanentFailure(f"OpenAI refused the request: {message}")
    return RetryLater(message)


def _video_request(client, clip: Clip, instructions: str, prompt: str, turn, *, with_audio: bool = True,
                   create: Callable[..., dict] = None) -> str:
    """One request that reads one clip through video_read (client mode), answering every read the
    model asks for, until it gives its answer. Raises BadOutput on an empty or cut-off answer."""
    create = create or create_response
    history: list = [{
        "role": "user",
        "content": [
            {"type": "input_video_reference", "execution": "client", "video_id": clip.video_id},
            {"type": "input_text", "text": prompt},
        ],
    }]
    frames_left = VIDEO_READ_MAX_FRAMES_PER_CALL
    for round_no in range(VIDEO_MAX_READ_ROUNDS + 2):
        try:
            resp = create(
                client,
                model=VIDEO_MODEL,
                instructions=instructions,
                input=history,
                tools=[{"type": "video_read", "execution": "client"}],
                reasoning={"effort": VIDEO_REASONING_EFFORT},
                store=False,
                include=["reasoning.encrypted_content"],
            )
        except (BadOutput, PermanentFailure, RetryLater):
            raise
        except Exception as e:
            if with_audio and "audio_too_large" in str(e):
                return _video_request(client, clip, instructions, prompt, turn, with_audio=False, create=create)
            raise _classify(e) from e
        _record(turn, resp)
        outputs = resp.get("output") or []
        calls = [o for o in outputs if isinstance(o, dict) and o.get("type", "").endswith("_call")
                 and o.get("execution") == "client" and o.get("type") != "function_call"]
        if not calls:
            if resp.get("status") == "incomplete":
                raise BadOutput("The model's answer was cut off")
            text = _output_text(resp)
            if not text:
                raise BadOutput("The model gave an empty answer")
            return text
        # Stateless: the full response output goes back in, followed by our results.
        history.extend(outputs)
        out_of_rounds = round_no >= VIDEO_MAX_READ_ROUNDS
        for call in calls:
            kind = call.get("type")
            if kind == "video_read_call":
                if out_of_rounds:
                    result, used = ("You have read enough of this clip. Finish your answer now.", 0)
                else:
                    result, used = clip.read(call, frames_left, with_audio)
                    frames_left -= used
                history.append({"type": "video_read_call_output", "call_id": call.get("call_id"),
                                "execution": "client", "status": "completed", "output": result})
            elif kind == "video_metadata_call":
                history.append({"type": "video_metadata_call_output", "call_id": call.get("call_id"),
                                "execution": "client", "output": clip.metadata()})
            else:
                history.append({"type": f"{kind}_output", "call_id": call.get("call_id"),
                                "execution": "client", "status": "completed", "output": "Not available."})
    raise BadOutput("The model kept reading and never answered")


def _text_request(client, instructions: str, prompt: str, turn, *, create: Callable[..., dict] = None) -> str:
    """A text-only request (chapters, the draft, the timestamp check)."""
    create = create or create_response
    try:
        resp = create(client, model=VIDEO_MODEL, instructions=instructions,
                      input=[{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                      reasoning={"effort": VIDEO_REASONING_EFFORT}, store=False)
    except (BadOutput, PermanentFailure, RetryLater):
        raise
    except Exception as e:
        raise _classify(e) from e
    _record(turn, resp)
    if resp.get("status") == "incomplete":
        raise BadOutput("The model's answer was cut off")
    text = _output_text(resp)
    if not text:
        raise BadOutput("The model gave an empty answer")
    return text


def with_retries(step: Callable[["llm_usage.TurnUsage"], Any], charged, uncharged,
                 *, sleep: Optional[Callable[[float], None]] = None, clock_fn: Callable[[], float] = time.monotonic,
                 budget_s: Optional[float] = None, max_attempts: Optional[int] = None) -> Any:
    """Runs `step` with retries. Each attempt's calls are kept apart, then added to `charged`, or to
    `uncharged` when the attempt failed on an empty or cut-off answer (Lan's rule: retries caused
    by bad model output are not charged). Raises RetryLater when the budget is spent."""
    sleep = sleep or time.sleep
    started = clock_fn()
    budget = VIDEO_RETRY_MAX_S if budget_s is None else budget_s
    attempts = max_attempts or VIDEO_RETRY_MAX
    last: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        turn = llm_usage.TurnUsage()
        try:
            value = step(turn)
            charged.merge(turn)
            return value
        except BadOutput as e:
            uncharged.merge(turn)
            last, wait = e, 1.0
        except RetryLater as e:
            charged.merge(turn)
            last, wait = e, e.retry_after_s or min(60.0, 2.0 ** attempt)
        except PermanentFailure:
            charged.merge(turn)
            raise
        wait = wait * (0.75 + random.random() / 2)
        if attempt == attempts or clock_fn() - started + wait > budget:
            break
        _logger.warning("video analysis retry %s/%s in %.1fs: %s", attempt, attempts, wait, last)
        sleep(wait)
    retry_after = last.retry_after_s if isinstance(last, RetryLater) and last.retry_after_s else 60.0
    raise RetryLater(str(last) if last else "retry budget spent", retry_after)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_EVIDENCE_RULES = (
    "This video was uploaded as evidence in a legal case. Be strictly factual. Never identify who "
    "anyone is, never guess at intent, fault or guilt, and never offer legal conclusions. Say so "
    "plainly where the picture or sound is unclear, and never fill a gap with a guess. "
    "Write every time in the clip as [hh:mm:ss] from the start of this clip, in square brackets. "
    "Where the footage shows its own clock, add it in words without brackets, like (on-screen "
    "clock 14:03:22)."
)

_SEGMENT_PROMPT = (
    "Read the whole clip and write a timeline of what happens in it, one line per event, each line "
    "starting with its [hh:mm:ss]. Cover the setting, people (described, never identified), "
    "vehicles and objects, any visible damage or injuries, text on screen, and speech heard (what "
    "is said, and who appears to say it). Note any stretch where nothing changes, and any "
    "stretch you could not see or hear clearly."
)


def segment_prompt(filename: str, index: int, start_sec: float, end_sec: float, question: Optional[str]) -> str:
    where = (f"This clip is part {index + 1} of the video \"{filename or 'video'}\", covering "
             f"{clock(start_sec)} to {clock(end_sec)} of the full video.")
    if question:
        return (f"{where}\n\nAnswer this question from what the clip shows and what can be heard in it, "
                f"citing each moment with its [hh:mm:ss]. If the clip doesn't show it, say so.\n\n"
                f"Question: {question}")
    return f"{where}\n\n{_SEGMENT_PROMPT}"


_FINAL_PARTS = ("Summary", "Sequence of events", "People, vehicles and objects", "Key moments",
                "Audio against picture", "Gaps and limits")

_FINAL_RULES = (
    "You are writing the analysis of a video uploaded as evidence in a legal case, from the "
    "timelines of its parts (made by looking at the video), its transcript, and the case's details. "
    "Be strictly factual: never identify anyone, never guess at intent, fault or guilt, and never "
    "offer legal conclusions. Times are [hh:mm:ss] in the full video."
)


# ---------------------------------------------------------------------------
# The two jobs
# ---------------------------------------------------------------------------

def analyze_segment(client, media: dict, index: int, start_sec: float, end_sec: float, filename: str = "",
                    question: Optional[str] = None, *, charged=None, uncharged=None,
                    create: Callable[..., dict] = None, sleep: Optional[Callable[[float], None]] = None,
                    budget_s: Optional[float] = None, max_attempts: Optional[int] = None) -> str:
    """A factual timeline of one part (or an answer to `question` about it), with every [hh:mm:ss]
    moved to the full video's time."""
    charged = charged if charged is not None else llm_usage.current()
    uncharged = uncharged if uncharged is not None else llm_usage.TurnUsage()
    clip = Clip(media)
    prompt = segment_prompt(filename, index, start_sec, end_sec, question)
    text = with_retries(lambda turn: _video_request(client, clip, _EVIDENCE_RULES, prompt, turn, create=create),
                        charged, uncharged, sleep=sleep, budget_s=budget_s, max_attempts=max_attempts)
    return shift_timestamps(text, clip.start_sec)


def _timeline_block(timelines: list[dict]) -> str:
    return "\n\n".join(
        f"Part {int(t['index']) + 1} ({clock(float(t['start_sec']))} to {clock(float(t['end_sec']))}):\n{(t.get('timeline') or '').strip()}"
        for t in sorted(timelines, key=lambda t: int(t["index"]))
    )


def _chapters(client, timelines: list[dict], turn_step, create) -> list[str]:
    """Groups of parts small enough for one call, each condensed into a chapter that keeps its times."""
    groups, current, size = [], [], 0
    for t in sorted(timelines, key=lambda t: int(t["index"])):
        n = len(t.get("timeline") or "") + 80
        if current and size + n > VIDEO_FINAL_TIMELINE_CHARS:
            groups.append(current)
            current, size = [], 0
        current.append(t)
        size += n
    if current:
        groups.append(current)
    if len(groups) == 1:
        return [_timeline_block(groups[0])]
    chapters = []
    for g in groups:
        prompt = ("Condense these timelines into one chapter of the video. Keep every event that "
                  "matters, each with its [hh:mm:ss]; drop only repetition and stretches where "
                  "nothing changes.\n\n" + _timeline_block(g))
        chapters.append(turn_step(lambda turn, p=prompt: _text_request(client, _FINAL_RULES, p, turn, create=create)))
    return chapters


def _parse_json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        value = json.loads(m.group(0))
        return value if isinstance(value, dict) else None
    except ValueError:
        return None


def final_analysis(client, timelines: list[dict], transcript: str, case_context: str, segments_media: list[dict],
                   filename: str = "", *, charged=None, uncharged=None, create: Callable[..., dict] = None,
                   sleep: Optional[Callable[[float], None]] = None, budget_s: Optional[float] = None) -> str:
    """One analysis of the whole video, in four steps: chapters when the timelines are too long for
    one call, a draft with its key moments, a second look at each key moment's part, and a check
    that every timestamp is supported by a timeline or a second look."""
    charged = charged if charged is not None else llm_usage.current()
    uncharged = uncharged if uncharged is not None else llm_usage.TurnUsage()
    started = time.monotonic()
    total = VIDEO_RETRY_MAX_S * 3 if budget_s is None else budget_s

    def step(fn):
        left = max(1.0, total - (time.monotonic() - started))
        return with_retries(fn, charged, uncharged, sleep=sleep, budget_s=left)

    chapters = _chapters(client, timelines, step, create)
    material = "\n\n".join(chapters)
    context = (f"Video: \"{filename or 'video'}\"\n\nCase details:\n{case_context or '(none given)'}\n\n"
               f"Timelines:\n{material}\n\nTranscript of what is said:\n{transcript or '(no speech)'}")

    def draft_step(turn):
        raw = _text_request(client, _FINAL_RULES, (
            "Write a draft analysis with these six parts, as markdown headings: " + "; ".join(_FINAL_PARTS) + ". "
            "Then pick up to " + str(VIDEO_FINAL_SECOND_LOOKS) + " key moments worth a closer look. "
            "Answer with one JSON object only: {\"analysis\": \"<the markdown>\", \"key_moments\": "
            "[{\"at_sec\": <seconds in the full video>, \"what\": \"<what to check>\"}]}.\n\n" + context), turn, create=create)
        parsed = _parse_json(raw)
        if not parsed or not isinstance(parsed.get("analysis"), str) or not parsed["analysis"].strip():
            raise BadOutput("The draft was not the JSON asked for")
        return parsed

    draft = step(draft_step)
    media_by_index = {int(m["segment_index"]): m for m in segments_media or []}
    looks = []
    for moment in (draft.get("key_moments") or [])[:VIDEO_FINAL_SECOND_LOOKS]:
        try:
            at = float(moment.get("at_sec"))
        except (TypeError, ValueError):
            continue
        media = next((m for m in media_by_index.values() if float(m["start_sec"]) <= at < float(m["end_sec"]) + 0.001), None)
        if not media or not media.get("frame_count"):
            continue
        rel = at - float(media["start_sec"])
        question = (f"Look closely around [{clock(rel)}] in this clip. The draft says: {moment.get('what') or ''}. "
                    "Describe exactly what is visible and heard there, and whether it matches.")
        clip = Clip(media)
        prompt = segment_prompt(filename, int(media["segment_index"]), float(media["start_sec"]), float(media["end_sec"]), question)
        try:
            note = step(lambda turn, c=clip, p=prompt: _video_request(client, c, _EVIDENCE_RULES, p, turn, create=create))
            looks.append(f"At [{clock(at)}]: {shift_timestamps(note, float(media['start_sec']))}")
        except RetryLater:
            # The check below marks what couldn't be looked at again as unconfirmed.
            looks.append(f"At [{clock(at)}]: the closer look did not finish.")

    def check_step(turn):
        return _text_request(client, _FINAL_RULES, (
            "Write the final analysis from the draft below, with exactly these six markdown headings in "
            "this order: " + "; ".join(_FINAL_PARTS) + ". Use the closer looks to correct it. Every "
            "statement with a [hh:mm:ss] must be supported by a timeline or a closer look: remove it, or "
            "mark it (unconfirmed). Answer with the markdown only.\n\n"
            f"Draft:\n{draft['analysis']}\n\nCloser looks:\n" + ("\n\n".join(looks) or "(none)") +
            "\n\n" + context), turn, create=create)

    analysis = step(check_step)
    missing = [p for p in _FINAL_PARTS if p.lower() not in analysis.lower()]
    if missing:
        _logger.warning("final video analysis is missing parts: %s", missing)
    return analysis


# ---------------------------------------------------------------------------
# The chat tool: which parts a question is about
# ---------------------------------------------------------------------------

_TIME_IN_QUESTION = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])")


def pick_segments(timelines: list[dict], question: str, top_n: int = 2) -> list[int]:
    """The indexes of the parts a follow-up question is about: a part that holds a time the
    question names comes first, then bm25 over the stored timelines."""
    if not timelines:
        return []
    picked: list[int] = []
    for m in _TIME_IN_QUESTION.finditer(question or ""):
        at = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        for t in timelines:
            if float(t["start_sec"]) <= at < float(t["end_sec"]) and int(t["index"]) not in picked:
                picked.append(int(t["index"]))
                break
    if len(picked) < top_n:
        from bm25 import rank

        order = rank([t.get("timeline") or "" for t in timelines], question or "")
        for i in order:
            idx = int(timelines[i]["index"])
            if idx not in picked:
                picked.append(idx)
            if len(picked) >= top_n:
                break
    return picked[:top_n]


# ---------------------------------------------------------------------------
# Answers given once (idempotency_key)
# ---------------------------------------------------------------------------

_DONE_TTL_S = 6 * 3600
_done: dict[str, tuple[float, dict]] = {}
_running: dict[str, threading.Event] = {}
_done_lock = threading.Lock()


def run_once(key: Optional[str], work: Callable[[], dict], wait_s: float = 900) -> dict:
    """Runs `work` once per idempotency key. A repeat of a finished request gets its result back
    with no usage (no calls were made for it); a repeat of one still running waits for it."""
    if not key:
        return work()
    now = time.time()
    with _done_lock:
        for k in [k for k, (exp, _) in _done.items() if exp < now]:
            _done.pop(k, None)
        if key in _done:
            return _replayed(_done[key][1])
        event = _running.get(key)
        mine = event is None
        if mine:
            event = _running[key] = threading.Event()
    if not mine:
        event.wait(wait_s)
        with _done_lock:
            if key in _done:
                return _replayed(_done[key][1])
        return {"status": "retry_later", "retry_after_s": 60, "error": "The same request is still running",
                "model": VIDEO_MODEL, "usage": llm_usage.TurnUsage().to_dict()}
    try:
        result = work()
        if result.get("status") == "ok":
            with _done_lock:
                _done[key] = (time.time() + _DONE_TTL_S, result)
        return result
    finally:
        with _done_lock:
            _running.pop(key, None)
        event.set()


def _replayed(result: dict) -> dict:
    out = {k: v for k, v in result.items() if k not in ("usage", "uncharged_usage")}
    out["usage"] = llm_usage.TurnUsage().to_dict()
    return out


def respond(work: Callable[[Any, Any], Any], key: str, client_factory: Callable[[], Any]) -> dict:
    """Runs one endpoint's work and shapes its answer: {status, <key>, retry_after_s, error, model,
    usage, uncharged_usage?}."""
    charged = llm_usage.start_turn()
    uncharged = llm_usage.TurnUsage()
    out: dict = {"model": VIDEO_MODEL}
    try:
        out[key] = work(charged, uncharged)
        out["status"] = "ok"
    except RetryLater as e:
        out.update(status="retry_later", retry_after_s=int(e.retry_after_s or 60), error=str(e))
    except PermanentFailure as e:
        out.update(status="permanent_failure", error=str(e))
    except Exception as e:  # never a 500: the caller re-queues on retry_later
        _logger.exception("video analysis failed")
        out.update(status="retry_later", retry_after_s=60, error=str(e))
    out["usage"] = charged.to_dict()
    if not uncharged.is_empty():
        out["uncharged_usage"] = uncharged.to_dict()
    return out
