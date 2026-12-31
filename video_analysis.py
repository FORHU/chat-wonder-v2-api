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

The Bedrock backup (bedrock_fallback, PR 228): OpenAI first. When OpenAI answers that the account is
out of credits, every video request goes to GPT-6.3 Astra on Amazon Bedrock instead, through the
same switch the chat uses (and its 5-minute stay). Bedrock's model takes text and images only, and
has no video_read tool, so on Bedrock:
- a part's frames are chosen here (VIDEO_BEDROCK_FPS a second) and sent as images in the user
  message, each after a text label with its [hh:mm:ss]; never inside a tool result;
- the part's timed transcript (ilovelawyer-api, from Transcribe's word times) gives the speech;
- TwelveLabs Pegasus 1.5 (InvokeModel, VIDEO_PEGASUS_MODEL) listens to a small copy of the part
  and notes the other sounds with their times. The copy comes through a presigned link and is
  sent in the request body, so Bedrock never reads the bucket;
- after the first pass the model may ask to see up to VIDEO_BEDROCK_CLOSER_LOOKS moments again,
  sent at VIDEO_BEDROCK_CLOSER_FPS a second in one more request;
- the text steps (chapters, draft, check) are the same requests, on Bedrock's twin of the model.
A part made on Bedrock starts with a note saying so, which the final analysis repeats under Gaps
and limits. Usage is recorded as "bedrock/<model id>"; Pegasus's row carries video_seconds.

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
import contextvars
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

import bedrock_fallback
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
# New frames handed to the model in one request, across all its reads. Once spent, reads get a
# note asking the model to finish. Each round re-sends the earlier frames too, so this alone
# doesn't bound the cost: VIDEO_READ_MAX_INPUT_TOKENS and VIDEO_READ_ROUND_INPUT_CEILING do.
VIDEO_READ_MAX_FRAMES_PER_CALL = _env_int("VIDEO_READ_MAX_FRAMES_PER_CALL", 720)
# Round trips (model asks to read, we answer) in one request before the model is asked to finish.
VIDEO_MAX_READ_ROUNDS = _env_int("VIDEO_MAX_READ_ROUNDS", 16)
# Every round re-sends the whole conversation, earlier frames and sound included, so the frame
# budget above doesn't bound what a part costs. These do: the input tokens of all rounds together,
# and a ceiling under the long-context line for any one round (frames are rationed so the next
# round stays under it). Past either, reads get the note asking the model to finish.
VIDEO_READ_MAX_INPUT_TOKENS = _env_int("VIDEO_READ_MAX_INPUT_TOKENS", 1_200_000)
VIDEO_READ_ROUND_INPUT_CEILING = _env_int("VIDEO_READ_ROUND_INPUT_CEILING", 250_000)
# Rough tokens of one frame at the size reads use (768x432), for rationing frames between rounds.
VIDEO_TOKENS_PER_FRAME = _env_int("VIDEO_TOKENS_PER_FRAME", 400)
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

# The Bedrock backup (see the module docstring). Frames a second on the first pass, and the size
# each is sent at (kept to the frame's shape, within this box): about 400 tokens a frame, so a
# 4-minute part at 1 a second is about 96,000 tokens.
VIDEO_BEDROCK_FPS = _env_float("VIDEO_BEDROCK_FPS", 1)
VIDEO_BEDROCK_FRAME_SIZE = os.getenv("VIDEO_BEDROCK_FRAME_SIZE") or "768x432"
# Moments the model may ask to see again after the first pass, how long each may be, and the
# frame rate they are sent at (MediaConvert saves 2 a second, so 2 sends every saved frame).
VIDEO_BEDROCK_CLOSER_LOOKS = _env_int("VIDEO_BEDROCK_CLOSER_LOOKS", 3)
VIDEO_BEDROCK_CLOSER_LOOK_S = _env_float("VIDEO_BEDROCK_CLOSER_LOOK_S", 20)
VIDEO_BEDROCK_CLOSER_FPS = _env_float("VIDEO_BEDROCK_CLOSER_FPS", 2)
# The stretch looked at for a final-analysis second look, and for a chat question naming a time.
VIDEO_BEDROCK_SECOND_LOOK_S = 20
VIDEO_BEDROCK_CHAT_WINDOW_S = 30
# TwelveLabs Pegasus 1.5's Global profile, reachable from ap-southeast-1 with the Bedrock API key.
VIDEO_PEGASUS_MODEL = os.getenv("VIDEO_PEGASUS_MODEL") or "global.twelvelabs.pegasus-1-5-v1:0"
VIDEO_PEGASUS_ENABLED = (os.getenv("VIDEO_PEGASUS_ENABLED") or "true").strip().lower() not in ("0", "false", "no", "off")
# Pegasus takes a video in the request body up to 25 MB of base64.
VIDEO_PEGASUS_MAX_B64_BYTES = 25 * 1024 * 1024
VIDEO_PEGASUS_TIMEOUT_S = _env_float("VIDEO_PEGASUS_TIMEOUT_S", 120)
# The first line of every part (or closer look) made on the backup.
BACKUP_NOTE = ("(Made on the backup: from still frames, a timed transcript and a second model's "
               "description of the sound, not from the video itself.)")
BACKUP_NOTE_NO_SOUND = ("(Made on the backup: from still frames and a timed transcript, not from the "
                        "video itself; no sound other than speech was described.)")

_logger = logging.getLogger("video_analysis")


class BadOutput(Exception):
    """The model's answer was empty or cut off: retried, and not charged to the user."""


class PermanentFailure(Exception):
    """Retrying can't help (no access to the model, a request OpenAI refuses)."""


class RetryLater(Exception):
    def __init__(self, message: str, retry_after_s: Optional[float] = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class _SwitchToBedrock(Exception):
    """OpenAI is out of credits (or the switch is forced): run this step on Bedrock instead."""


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

def allowed_api_base(value) -> Optional[str]:
    """The ilovelawyer-api address a request said it came from, if it is one we may call back:
    https on ilovelawyer.com or one of its subdomains, with no user, port, path or query. One
    Chat Wonder serves more than one ilovelawyer-api (dev and production), so a video's frames
    are read from the API that sent it, not from ILOVELAWYER_API_BASE. Anything else is ignored,
    so the API key never goes to another host."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = urllib.parse.urlsplit(value.strip())
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.port not in (None, 443)
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment):
        return None
    if host != "ilovelawyer.com" and not host.endswith(".ilovelawyer.com"):
        return None
    return f"https://{host}"


def _api(api_base: Optional[str] = None) -> tuple[str, str]:
    base = allowed_api_base(api_base) or (os.getenv("ILOVELAWYER_API_BASE") or "").rstrip("/")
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


def fetch_media(case_document_id: str, segment_index: int, from_sec: float, to_sec: float,
                api_base: Optional[str] = None) -> dict:
    """GET /api/v1/case-document/:id/video-segments/:index/media?from=&to= (seconds in the full
    video): that range's frames ({atSec, url}) and the part's sound (audioUrl), as presigned links.
    Asked of `api_base` when the part's media named an allowed one (allowed_api_base)."""
    base, key = _api(api_base)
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


def _box(spec: str) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in spec.lower().split("x", 1))
        return max(16, w), max(16, h)
    except ValueError:
        return 768, 432


def _fit_data_url(data: bytes, box: tuple[int, int]) -> str:
    """The frame as a JPEG data URL, scaled down to fit `box` with its shape kept."""
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(data))
        if img.width > box[0] or img.height > box[1]:
            img = img.convert("RGB")
            img.thumbnail(box)
            out = io.BytesIO()
            img.save(out, format="JPEG", quality=85)
            data = out.getvalue()
    except Exception as e:  # keep the original frame rather than lose it
        _logger.warning("video frame resize failed: %s", e)
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


_LINE_TIME = re.compile(r"^\s*\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.\d+)?\]")


def lines_between(text: str, start_sec: float, rel_from: float, rel_to: float, max_chars: int = 20_000) -> str:
    """The lines of `text` (each starting with its [hh:mm:ss] in the full video) that fall between
    `rel_from` and `rel_to` seconds of a clip starting at `start_sec`, rewritten to the clip's own
    time. A line a little before the range is kept, since a sentence can start before it."""
    out: list[str] = []
    size = 0
    for line in (text or "").splitlines():
        m = _LINE_TIME.match(line)
        if not m:
            continue
        rel = _seconds(m) - start_sec
        if rel < rel_from - 3 or rel > rel_to:
            continue
        rewritten = _BRACKET_TIME.sub(lambda t: f"[{clock(max(0.0, _seconds(t) - start_sec))}]", line.strip())
        if size + len(rewritten) > max_chars:
            break
        out.append(rewritten)
        size += len(rewritten) + 1
    return "\n".join(out)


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
        # The part's lines of the timed transcript, and its sound notes from an earlier backup
        # run, each line starting with its [hh:mm:ss] in the full video.
        self.timed_transcript = str(media.get("timed_transcript") or "")
        stored = media.get("sound_notes")
        self.stored_sound_notes: Optional[str] = stored if isinstance(stored, str) else None
        self.video_id = f"seg-{self.segment_index}"
        # The API that sent this part, when it said so: its frames are read back from there.
        self.api_base = allowed_api_base(media.get("api_base"))
        if fetch is not None:
            self._fetch = fetch
        elif self.api_base:
            default_fetch = fetch_media
            self._fetch = lambda *a, **kw: default_fetch(*a, api_base=self.api_base, **kw)
        else:
            self._fetch = fetch_media
        self._get_bytes = get_bytes or _http_get_bytes
        self._audio: Optional[bytes] = None
        self._size: Optional[tuple[int, int]] = None
        self._sound_notes_done = False
        self._sound_notes: Optional[str] = None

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

    def frames(self, rel_from: float, rel_to: float, fps: float, exclude: tuple = ()) -> list[tuple[float, str]]:
        """(time in the clip, JPEG data URL) for the saved frames between `rel_from` and `rel_to`,
        `fps` a second, leaving out the times in `exclude`; for the Bedrock backup, which is sent
        frames as images. Downloaded through the media route's presigned links, a few at a time."""
        import concurrent.futures

        rel_from = max(0.0, rel_from)
        rel_to = min(self.duration, rel_to)
        if rel_to <= rel_from:
            return []
        media = self._fetch(self.case_document_id, self.segment_index,
                            self.start_sec + rel_from, self.start_sec + rel_to)
        shown = set(round(float(t), 2) for t in exclude)
        picked, last = [], None
        for f in media.get("frames") or []:
            t = round(float(f["atSec"]) - self.start_sec, 3)
            if t < rel_from or t > rel_to:
                continue
            if last is not None and fps > 0 and t - last < 1.0 / fps - 1e-6:
                continue
            last = t
            if round(t, 2) in shown:
                continue
            picked.append((t, f["url"]))
        box = _box(VIDEO_BEDROCK_FRAME_SIZE)
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            images = list(pool.map(lambda tu: _fit_data_url(self._get_bytes(tu[1]), box), picked))
        return [(t, img) for (t, _), img in zip(picked, images)]

    def sound_notes(self, charged, invoke: Callable[[dict], tuple] = None) -> Optional[str]:
        """The part's sound notes, with times in the full video: stored ones from an earlier backup
        run, else TwelveLabs Pegasus's, made once per part (charged to `charged`). None when there
        are none to be had (no sound, no small copy, Pegasus off or failed)."""
        if self.stored_sound_notes is not None:
            return self.stored_sound_notes
        if not self._sound_notes_done:
            self._sound_notes_done = True
            self._sound_notes = pegasus_sound_notes(self, charged, invoke)
        return self._sound_notes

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


# A closer look inside a chat turn has to stop by the time the chat tool answers, or it keeps
# spending after the turn's usage has been reported. analyze_segment sets this (a time.monotonic()
# value); every request checks it first and is given only the time that is left.
_DEADLINE: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar("video_deadline", default=None)


def _time_left() -> Optional[float]:
    """Seconds before the deadline, or None when there is none. Raises RetryLater once it has passed."""
    deadline = _DEADLINE.get()
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise RetryLater("The time for this look ran out", 60.0)
    return left


def create_response(client, **kwargs) -> dict:
    """One Responses API request, as plain JSON (the SDK may not know video_read's item types)."""
    left = _time_left()
    if left is not None:
        kwargs = {**kwargs, "timeout": left}
    raw = client.responses.with_raw_response.create(**kwargs)
    return raw.http_response.json() if hasattr(raw, "http_response") else json.loads(raw.text)


def _record(turn: "llm_usage.TurnUsage", resp: dict) -> int:
    """Adds the response's usage to `turn`; returns its input tokens."""
    usage = _get(resp, "usage") or {}
    prompt = int(_get(usage, "input_tokens", _get(usage, "prompt_tokens", 0)) or 0)
    turn.add(usage, _get(resp, "model") or VIDEO_MODEL, long_context=prompt > LONG_CONTEXT_INPUT_TOKENS)
    return prompt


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


def _bedrock_create(create: Callable[..., dict], kwargs: dict) -> dict:
    """One Responses request on Bedrock (PR 228's client, model map and retry with basic fields),
    labelled "bedrock/<model id>" for the usage record."""
    args = {**bedrock_fallback.responses_args(kwargs), "store": False}
    bedrock = bedrock_fallback.get_client()
    resp, model = bedrock_fallback.call_with_retry(lambda **kw: create(bedrock, **kw), args, responses=True)
    resp["model"] = bedrock_fallback.label(model)
    return resp


def _create_any(client, create: Callable[..., dict], **kwargs) -> dict:
    """OpenAI first; Bedrock while OpenAI is out of credits (bedrock_fallback's switch)."""
    if bedrock_fallback.should_skip_openai(client):
        return _bedrock_create(create, kwargs)
    try:
        return create(client, **kwargs)
    except Exception as e:
        if bedrock_fallback.should_fall_back(client, e):
            return _bedrock_create(create, kwargs)
        raise


def _video_request(client, clip: Clip, instructions: str, prompt: str, turn, *, with_audio: bool = True,
                   create: Callable[..., dict] = None) -> str:
    """One request that reads one clip through video_read (client mode), answering every read the
    model asks for, until it gives its answer. Raises BadOutput on an empty or cut-off answer."""
    create = create or create_response
    if bedrock_fallback.should_skip_openai(client):
        raise _SwitchToBedrock()
    history: list = [{
        "role": "user",
        "content": [
            {"type": "input_video_reference", "execution": "client", "video_id": clip.video_id},
            {"type": "input_text", "text": prompt},
        ],
    }]
    frames_left = VIDEO_READ_MAX_FRAMES_PER_CALL
    input_spent = 0
    for round_no in range(VIDEO_MAX_READ_ROUNDS + 2):
        _time_left()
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
            # Out of credits partway: the part starts again on Bedrock (a video_read conversation
            # can't be carried over). What was spent on OpenAI stays recorded.
            if bedrock_fallback.should_fall_back(client, e):
                raise _SwitchToBedrock() from e
            if with_audio and "audio_too_large" in str(e):
                return _video_request(client, clip, instructions, prompt, turn, with_audio=False, create=create)
            raise _classify(e) from e
        round_input = _record(turn, resp)
        input_spent += round_input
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
        # Frames the next round can carry and stay under the per-round ceiling.
        room = max(0, (VIDEO_READ_ROUND_INPUT_CEILING - round_input) // max(1, VIDEO_TOKENS_PER_FRAME))
        out_of_rounds = (round_no >= VIDEO_MAX_READ_ROUNDS or input_spent >= VIDEO_READ_MAX_INPUT_TOKENS
                         or room <= 0)
        for call in calls:
            kind = call.get("type")
            if kind == "video_read_call":
                if out_of_rounds:
                    result, used = ("You have read enough of this clip. Finish your answer now.", 0)
                else:
                    # With nothing left, read() answers with the note that the budget is spent.
                    result, used = clip.read(call, max(0, min(frames_left, room)), with_audio)
                    frames_left -= used
                    room -= used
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
        resp = _create_any(client, create, model=VIDEO_MODEL, instructions=instructions,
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
        except Exception:
            # Any other error (the switch to Bedrock included) (an expired frame link, a frame that won't open) still keeps what
            # this attempt already spent on the model, so it is reported and charged.
            charged.merge(turn)
            raise
        if isinstance(last, RetryLater) and last.retry_after_s:
            # The provider asked for this wait: never come back sooner, only a little later.
            wait = last.retry_after_s * (1 + random.random() / 4)
        else:
            wait = wait * (0.75 + random.random() / 2)
        if attempt == attempts or clock_fn() - started + wait > budget:
            break
        _logger.warning("video analysis retry %s/%s in %.1fs: %s", attempt, attempts, wait, last)
        sleep(wait)
    retry_after = last.retry_after_s if isinstance(last, RetryLater) and last.retry_after_s else 60.0
    raise RetryLater(str(last) if last else "retry budget spent", retry_after)


# ---------------------------------------------------------------------------
# The Bedrock backup: frames as images, the timed transcript, Pegasus for sound
# ---------------------------------------------------------------------------

_PEGASUS_PROMPT = (
    "This video was uploaded as evidence in a legal case. Listen to its sound only. List every "
    "sound that is not speech (for example a horn, a crash, braking, a bang, a door, footsteps, "
    "an alarm, a siren, music, a dog) and every change in how people speak (shouting, crying, "
    "screaming, whispering, a raised or calm voice), each with the second it starts and ends. "
    "Do not transcribe what is said, do not identify anyone, and do not guess at what caused a "
    "sound if it isn't clear: describe what is heard. If nothing but ordinary speech is heard, "
    "return an empty list."
)

_PEGASUS_SCHEMA = {
    "type": "object",
    "properties": {
        "sounds": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                    "kind": {"type": "string", "enum": ["sound", "voice", "music"]},
                    "description": {"type": "string"},
                },
                "required": ["start_sec", "description"],
            },
        }
    },
    "required": ["sounds"],
}


def _bedrock_runtime_url() -> str:
    """bedrock-runtime's own endpoint, from the same region (or base URL) as PR 228's client."""
    return bedrock_fallback.base_url().rsplit("/openai/v1", 1)[0].rstrip("/")


def _pegasus_invoke(body: dict) -> tuple[dict, dict]:
    """InvokeModel on Pegasus with the Bedrock API key: (the answer, its response headers)."""
    key = (os.getenv("AWS_BEARER_TOKEN_BEDROCK") or "").strip()
    if not key:
        raise PermanentFailure("AWS_BEARER_TOKEN_BEDROCK is not set")
    url = f"{_bedrock_runtime_url()}/model/{urllib.parse.quote(VIDEO_PEGASUS_MODEL, safe='')}/invoke"
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=VIDEO_PEGASUS_TIMEOUT_S) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return json.loads(resp.read().decode("utf-8")), headers


def _number(obj: Any, name: str) -> Optional[float]:
    """`name` in Pegasus's answer, at the top or one level down (includeMetering's fields)."""
    if not isinstance(obj, dict):
        return None
    for holder in [obj] + [v for v in obj.values() if isinstance(v, dict)]:
        try:
            if holder.get(name) is not None:
                return float(holder[name])
        except (TypeError, ValueError):
            pass
    return None


def pegasus_sound_notes(clip: "Clip", charged, invoke: Callable[[dict], tuple] = None) -> Optional[str]:
    """TwelveLabs Pegasus 1.5's notes on one part's sounds other than speech, one line each with
    its [hh:mm:ss] in the full video ("" when it noted none), or None when it couldn't run. Sent
    the part's small copy (MediaConvert's low-bitrate MP4, through a presigned link) in the
    request body. Its usage is added to `charged` as one row: seconds of video and output tokens,
    the two things Pegasus bills by."""
    if not VIDEO_PEGASUS_ENABLED or not clip.has_audio:
        return None
    try:
        media = clip._fetch(clip.case_document_id, clip.segment_index, clip.start_sec, clip.start_sec + 0.5)
        url = media.get("smallVideoUrl")
        if not url:
            return None
        encoded = base64.b64encode(clip._get_bytes(url)).decode("ascii")
    except Exception as e:
        _logger.warning("video sound notes: no small copy for part %s: %s", clip.segment_index, e)
        return None
    if len(encoded) > VIDEO_PEGASUS_MAX_B64_BYTES:
        _logger.warning("video sound notes: part %s's small copy is %s bytes as base64, over Pegasus's limit",
                        clip.segment_index, len(encoded))
        return None
    body = {
        "analysis_mode": "general",
        "inputPrompt": _PEGASUS_PROMPT,
        "mediaSource": {"base64String": encoded},
        "temperature": 0,
        "maxOutputTokens": 4096,
        "responseFormat": {"type": "json_schema", "jsonSchema": _PEGASUS_SCHEMA},
        "includeMetering": True,
    }
    try:
        answer, headers = (invoke or _pegasus_invoke)(body)
    except Exception as e:
        _logger.warning("video sound notes: Pegasus failed on part %s: %s", clip.segment_index, e)
        return None
    message = answer.get("message") if isinstance(answer, dict) else None
    seconds = _number(answer, "inputVideoSecond")
    tokens = _number(answer, "outputTokenCount")
    if tokens is None:
        try:
            tokens = float(headers.get("x-amzn-bedrock-output-token-count"))
        except (TypeError, ValueError):
            tokens = (len(message or "") + 3) // 4
    charged.add_video(bedrock_fallback.label(VIDEO_PEGASUS_MODEL),
                      seconds if seconds is not None else clip.duration, int(tokens or 0))
    parsed = _parse_json(message or "")
    if not parsed or not isinstance(parsed.get("sounds"), list):
        _logger.warning("video sound notes: Pegasus's answer for part %s was not the JSON asked for", clip.segment_index)
        return None
    lines = []
    for item in parsed["sounds"]:
        if not isinstance(item, dict) or not str(item.get("description") or "").strip():
            continue
        try:
            start = max(0.0, float(item.get("start_sec")))
        except (TypeError, ValueError):
            continue
        kind = item.get("kind") if item.get("kind") in ("sound", "voice", "music") else "sound"
        end = item.get("end_sec")
        until = ""
        try:
            if end is not None and float(end) > start + 0.5:
                until = f" until [{clock(clip.start_sec + float(end))}]"
        except (TypeError, ValueError):
            pass
        lines.append(f"[{clock(clip.start_sec + start)}]{until} ({kind}) {str(item['description']).strip()}")
    if answer.get("stopReason") == "length":
        lines.append("(The sound notes were cut off here.)")
    return "\n".join(lines)


_BEDROCK_SOURCES = (
    "You can't watch this clip as a video here. Instead you are given its still frames, each after "
    "a label with its [hh:mm:ss] in the clip; a transcript of what is said, with times and speaker "
    "labels; and notes on the other sounds, made by a second model that listened to the clip. "
    "Treat the frames as what is seen. Treat the transcript and sound notes as what is heard, and "
    "say so when you rely on them (\"the sound notes report a bang at [00:01:12]\"). Never claim to "
    "have seen what happens between two frames."
)


def frame_label(t: float) -> str:
    """[hh:mm:ss] for a frame, with tenths when it falls between whole seconds ([00:01:12.5])."""
    whole = int(t)
    tenths = int(round((t - whole) * 10))
    if tenths >= 10:
        whole, tenths = whole + 1, 0
    return f"[{clock(whole)}{'.' + str(tenths) if tenths else ''}]"


def _frames_content(intro: str, frames: list[tuple[float, str]], tail: str) -> list[dict]:
    content: list[dict] = [{"type": "input_text", "text": intro}]
    for t, url in frames:
        content.append({"type": "input_text", "text": frame_label(t)})
        content.append({"type": "input_image", "image_url": url, "detail": "auto"})
    content.append({"type": "input_text", "text": tail})
    return content


def _bedrock_frames_request(client, instructions: str, content: list[dict], turn,
                            create: Callable[..., dict] = None) -> str:
    """One request on Bedrock with frames as images in the user message (never in a tool result)."""
    create = create or create_response
    try:
        resp = _bedrock_create(create, dict(
            model=VIDEO_MODEL, instructions=instructions, input=[{"role": "user", "content": content}],
            reasoning={"effort": VIDEO_REASONING_EFFORT}, store=False))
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


def _heard(clip: "Clip", notes: Optional[str], rel_from: float, rel_to: float) -> str:
    transcript = lines_between(clip.timed_transcript, clip.start_sec, rel_from, rel_to)
    sounds = lines_between(notes or "", clip.start_sec, rel_from, rel_to) if notes else ""
    return ("Transcript of what is said (times in this clip):\n" + (transcript or "(no speech in this stretch)") +
            "\n\nSound notes (times in this clip):\n" +
            (sounds or ("(no sounds other than speech were noted)" if notes is not None else
                        "(not available: describe only what is seen and said)")))


def _closer_looks(parsed: dict, duration: float) -> list[tuple[float, float, str]]:
    looks = []
    for item in parsed.get("closer_looks") or []:
        if not isinstance(item, dict):
            continue
        try:
            start = max(0.0, float(item.get("start_seconds")))
            end = min(duration, float(item.get("end_seconds")))
        except (TypeError, ValueError):
            continue
        if end <= start:
            continue
        end = min(end, start + VIDEO_BEDROCK_CLOSER_LOOK_S)
        looks.append((start, end, str(item.get("why") or "").strip()))
        if len(looks) >= VIDEO_BEDROCK_CLOSER_LOOKS:
            break
    return looks


def _bedrock_timeline(client, clip: "Clip", prompt: str, turn, charged, *,
                      create: Callable[..., dict] = None, invoke: Callable[[dict], tuple] = None,
                      info: Optional[dict] = None) -> str:
    """A part's timeline on Bedrock: Pegasus's sound notes, the frames at VIDEO_BEDROCK_FPS with
    the timed transcript, then a closer look at the moments the model asks for."""
    notes = clip.sound_notes(charged, invoke)
    if info is not None:
        info.update(sound=notes is not None, sound_notes=notes)
    frames = clip.frames(0, clip.duration, VIDEO_BEDROCK_FPS)
    if not frames:
        raise PermanentFailure("No frames were found for this part")
    per_second = f"{VIDEO_BEDROCK_FPS:g}"
    first = _bedrock_frames_request(client, _EVIDENCE_RULES + " " + _BEDROCK_SOURCES, _frames_content(
        f"{prompt}\n\nThe frames below are {per_second} a second, covering the whole clip.",
        frames,
        _heard(clip, notes, 0, clip.duration) + "\n\n"
        "Answer with one JSON object only: {\"timeline\": \"<the timeline, one line per event, each "
        "starting with its [hh:mm:ss]>\", \"closer_looks\": [{\"start_seconds\": <seconds in the clip>, "
        "\"end_seconds\": <seconds>, \"why\": \"<what to check>\"}]}. In closer_looks, list up to "
        f"{VIDEO_BEDROCK_CLOSER_LOOKS} stretches of at most {VIDEO_BEDROCK_CLOSER_LOOK_S:g} seconds "
        "where these frames are too far apart to be sure what happened (fast movement, a moment "
        "between two frames); you will be shown every saved frame there. Use [] if none."), turn, create)
    parsed = _parse_json(first)
    if not parsed or not isinstance(parsed.get("timeline"), str) or not parsed["timeline"].strip():
        raise BadOutput("The timeline was not the JSON asked for")
    timeline = parsed["timeline"].strip()
    looks = _closer_looks(parsed, clip.duration)
    shown = tuple(t for t, _ in frames)
    extra: list[tuple[float, str]] = []
    heard = []
    for start, end, why in looks:
        got = clip.frames(start, end, VIDEO_BEDROCK_CLOSER_FPS, exclude=shown + tuple(t for t, _ in extra))
        if got:
            extra.extend(got)
            heard.append(f"From [{clock(start)}] to [{clock(end)}] ({why or 'a closer look'}):\n" + _heard(clip, notes, start, end))
    if extra:
        extra.sort(key=lambda f: f[0])
        timeline = _bedrock_frames_request(client, _EVIDENCE_RULES + " " + _BEDROCK_SOURCES, _frames_content(
            f"{prompt}\n\nYour first timeline of this clip, made from one frame a second, is below. "
            "You asked to look more closely at some stretches; the frames that fall between the ones "
            "you saw there follow it.\n\nFirst timeline:\n" + timeline,
            extra,
            "\n\n".join(heard) + "\n\nWrite the whole timeline again, corrected with what these frames "
            "show, in the same form: one line per event, each starting with its [hh:mm:ss]. Answer with "
            "the timeline only."), turn, create)
    return f"{BACKUP_NOTE if notes is not None else BACKUP_NOTE_NO_SOUND}\n\n{timeline}"


def _time_in(question: str, clip: "Clip") -> Optional[float]:
    """The first time a question names that falls in the clip, in the clip's own seconds. Times in a
    question are the full video's."""
    for m in _TIME_IN_QUESTION.finditer(question or ""):
        at = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if clip.start_sec <= at <= clip.end_sec:
            return at - clip.start_sec
    return None


def _bedrock_look(client, clip: "Clip", prompt: str, turn, *, center: Optional[float], window_s: float,
                  create: Callable[..., dict] = None) -> str:
    """A question about a clip on Bedrock: `window_s` around `center` at every saved frame, or the
    whole clip at VIDEO_BEDROCK_FPS when no time is given. Uses the part's stored sound notes;
    Pegasus isn't called for a question."""
    notes = clip.stored_sound_notes
    if center is None:
        rel_from, rel_to, fps = 0.0, clip.duration, VIDEO_BEDROCK_FPS
    else:
        rel_from, rel_to, fps = max(0.0, center - window_s / 2), min(clip.duration, center + window_s / 2), VIDEO_BEDROCK_CLOSER_FPS
    frames = clip.frames(rel_from, rel_to, fps)
    if not frames:
        raise PermanentFailure("No frames were found for this part")
    answer = _bedrock_frames_request(client, _EVIDENCE_RULES + " " + _BEDROCK_SOURCES, _frames_content(
        f"{prompt}\n\nThe frames below run from [{clock(rel_from)}] to [{clock(rel_to)}] of this clip, "
        f"{fps:g} a second.", frames, _heard(clip, notes, rel_from, rel_to)), turn, create)
    return f"{BACKUP_NOTE if notes is not None else BACKUP_NOTE_NO_SOUND}\n\n{answer}"


def _look(client, clip: "Clip", prompt: str, turn, *, center: Optional[float], window_s: float,
          create: Callable[..., dict] = None) -> str:
    """A question about a clip: video_read on OpenAI, frames on Bedrock when OpenAI is out of credits."""
    try:
        return _video_request(client, clip, _EVIDENCE_RULES, prompt, turn, create=create)
    except _SwitchToBedrock:
        return _bedrock_look(client, clip, prompt, turn, center=center, window_s=window_s, create=create)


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


def question_in_clip_time(question: str, start_sec: float, end_sec: float) -> str:
    """The person asks in the full video's time ("what happens at 4:10?"), but video_read and the
    answer use the clip's own time. Each time in the question that falls in this clip is written
    as clip time, with the full-video time beside it; a time outside the clip is marked so."""
    def swap(m: re.Match) -> str:
        at = int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if start_sec <= at <= end_sec:
            return f"[{clock(at - start_sec)}] of this clip ({m.group(0)} in the full video)"
        return f"{m.group(0)} in the full video (outside this clip)"
    return _TIME_IN_QUESTION.sub(swap, question or "")


def segment_prompt(filename: str, index: int, start_sec: float, end_sec: float, question: Optional[str],
                   *, full_video_times: bool = False) -> str:
    """`full_video_times`: the question names times in the full video (a chat question), which are
    rewritten as clip time. A question written here already uses the clip's time."""
    where = (f"This clip is part {index + 1} of the video \"{filename or 'video'}\", covering "
             f"{clock(start_sec)} to {clock(end_sec)} of the full video.")
    if question:
        return (f"{where}\n\nAnswer this question from what the clip shows and what can be heard in it, "
                f"citing each moment with its [hh:mm:ss] from the start of this clip. If the clip doesn't "
                f"show it, say so.\n\nQuestion: "
                f"{question_in_clip_time(question, start_sec, end_sec) if full_video_times else question}")
    return f"{where}\n\n{_SEGMENT_PROMPT}"


_FINAL_PARTS = ("Summary", "Sequence of events", "People, vehicles and objects", "Key moments",
                "Audio against picture", "Gaps and limits")

_FINAL_RULES = (
    "You are writing the analysis of a video uploaded as evidence in a legal case, from the "
    "timelines of its parts (made by looking at the video), its transcript, and the case's details. "
    "Be strictly factual: never identify anyone, never guess at intent, fault or guilt, and never "
    "offer legal conclusions. Times are [hh:mm:ss] in the full video. A part whose timeline starts "
    "\"(Made on the backup\" was made from still frames, a timed transcript and (when it says so) a "
    "second model's description of the sound, not from the video itself: name those parts under "
    "Gaps and limits, and treat sounds in them as described, not heard."
)


# ---------------------------------------------------------------------------
# The two jobs
# ---------------------------------------------------------------------------

def analyze_segment(client, media: dict, index: int, start_sec: float, end_sec: float, filename: str = "",
                    question: Optional[str] = None, *, charged=None, uncharged=None,
                    create: Callable[..., dict] = None, sleep: Optional[Callable[[float], None]] = None,
                    budget_s: Optional[float] = None, max_attempts: Optional[int] = None,
                    info: Optional[dict] = None, invoke: Callable[[dict], tuple] = None,
                    deadline: Optional[float] = None) -> str:
    """A factual timeline of one part (or an answer to `question` about it), with every [hh:mm:ss]
    moved to the full video's time. OpenAI's video_read first; the Bedrock backup when OpenAI is out
    of credits (the whole part again, on Bedrock, if that happens partway). `info`, when given, is
    filled with provider ("openai" | "bedrock") and, for a backup timeline, sound (whether Pegasus's
    notes were used) and sound_notes (to keep with the part, times in the full video)."""
    charged = charged if charged is not None else llm_usage.current()
    uncharged = uncharged if uncharged is not None else llm_usage.TurnUsage()
    info = info if info is not None else {}
    clip = Clip(media)
    # A question here comes from the chat, in the full video's time.
    prompt = segment_prompt(filename, index, start_sec, end_sec, question, full_video_times=True)
    token = _DEADLINE.set(deadline) if deadline is not None else None

    def step(turn):
        try:
            text = _video_request(client, clip, _EVIDENCE_RULES, prompt, turn, create=create)
            info["provider"] = "openai"
            return text
        except _SwitchToBedrock:
            pass
        info["provider"] = "bedrock"
        if question:
            center = _time_in(question, clip)
            return _bedrock_look(client, clip, prompt, turn, center=center, window_s=VIDEO_BEDROCK_CHAT_WINDOW_S, create=create)
        return _bedrock_timeline(client, clip, prompt, turn, charged, create=create, invoke=invoke, info=info)

    try:
        text = with_retries(step, charged, uncharged, sleep=sleep, budget_s=budget_s, max_attempts=max_attempts)
    finally:
        if token is not None:
            _DEADLINE.reset(token)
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
    moments = draft.get("key_moments")
    for moment in (moments if isinstance(moments, list) else [])[:VIDEO_FINAL_SECOND_LOOKS]:
        if not isinstance(moment, dict):
            continue
        try:
            at = float(moment.get("at_sec"))
        except (TypeError, ValueError):
            continue
        media = next((m for m in media_by_index.values() if float(m["start_sec"]) <= at < float(m["end_sec"]) + 0.001), None)
        # A part with no frame_count sent still has frames if it has length; fetch_media says if not.
        if not media or media.get("frame_count") == 0 or float(media["end_sec"]) <= float(media["start_sec"]):
            continue
        rel = at - float(media["start_sec"])
        question = (f"Look closely around [{clock(rel)}] in this clip. The draft says: {moment.get('what') or ''}. "
                    "Describe exactly what is visible and heard there, and whether it matches.")
        clip = Clip(media)
        prompt = segment_prompt(filename, int(media["segment_index"]), float(media["start_sec"]), float(media["end_sec"]), question)
        try:
            note = step(lambda turn, c=clip, p=prompt, r=rel: _look(
                client, c, p, turn, center=r, window_s=VIDEO_BEDROCK_SECOND_LOOK_S, create=create))
            looks.append(f"At [{clock(at)}]: {shift_timestamps(note, float(media['start_sec']))}")
        except (RetryLater, PermanentFailure) as e:
            # One part that can't be looked at again (frames gone, nothing found) doesn't throw the
            # draft away: the check below marks what couldn't be looked at again as unconfirmed.
            _logger.warning("final video analysis: closer look at %s did not finish: %s", clock(at), e)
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
    with no usage (no calls were made for it) and the first run's usage as `replayed_usage`, so a
    caller whose first request timed out before the answer reached it can still record what that
    run cost (once: ilovelawyer-api records it only when it recorded nothing for the earlier try).
    A repeat of one still running waits for it."""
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
    out["replayed"] = True
    if result.get("usage") is not None:
        out["replayed_usage"] = result["usage"]
    if result.get("uncharged_usage") is not None:
        out["replayed_uncharged_usage"] = result["uncharged_usage"]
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
