"""Video analysis on the Bedrock backup (video_analysis.py with bedrock_fallback).

While OpenAI is out of credits, Bedrock's GPT-6.3 Astra is sent a part's frames as images, its
timed transcript, and TwelveLabs Pegasus's notes on its sounds, and may ask to see stretches again.
Every client is mocked: no live call, no S3, no video file.
"""

import asyncio
import base64
import io
import json
import os
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import httpx
import openai

import bedrock_fallback
import llm_usage
import the_server as srv
import video_analysis as va

BEDROCK_URL = "https://bedrock-runtime.ap-southeast-1.amazonaws.com/openai/v1"
OPENAI = NS(base_url="https://api.openai.com/v1/")
BEDROCK = NS(base_url=BEDROCK_URL)


def _jpeg(width=1280, height=720):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="JPEG")
    return out.getvalue()


JPEG = _jpeg()
SMALL = b"small-mp4-bytes"

# Part 2 of a video: 235 s to 475 s, frames saved at 2 a second.
MEDIA = {"case_document_id": "doc-1", "segment_index": 1, "start_sec": 235.0, "end_sec": 475.0,
         "frame_count": 480, "fps": 2, "has_audio": True,
         "timed_transcript": "[00:03:53] Speaker 0: Before the part.\n[00:04:25] Speaker 1: Stop the car.\n"
                             "[00:08:00] Speaker 0: After the part."}


def _error(cls, status, body):
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return cls("error", response=httpx.Response(status, request=request), body=body)


def out_of_credits():
    return _error(openai.RateLimitError, 429, {
        "message": "You exceeded your current quota, please check your plan and billing details.",
        "type": "insufficient_quota", "code": "insufficient_quota"})


def rate_limited():
    return _error(openai.RateLimitError, 429, {"message": "Rate limit reached", "code": "rate_limit_exceeded"})


class FakeApi:
    def __init__(self, small=SMALL):
        self.small = small
        self.fetches = []
        self.downloads = []

    def fetch(self, doc_id, index, from_sec, to_sec):
        self.fetches.append((round(from_sec, 3), round(to_sec, 3)))
        frames, t = [], 235.0
        while t <= 475.0:
            if from_sec - 1e-9 <= t <= to_sec + 1e-9:
                frames.append({"atSec": t, "url": f"https://signed/frame?t={t}"})
            t += 0.5
        return {"frames": frames, "audioUrl": "https://signed/audio.mp3", "smallVideoUrl": "https://signed/small.mp4"}

    def get_bytes(self, url):
        self.downloads.append(url)
        return self.small if "small" in url else JPEG


def answer(text, status="completed", model="global.openai.gpt-6.3-astra", input_tokens=96_000, output_tokens=900):
    return {"model": model, "status": status,
            "output": [{"type": "message", "content": [{"type": "output_text", "text": text}]}],
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                      "input_tokens_details": {"cached_tokens": 0}}}


class Script:
    """create_response stand-in that also records which client each request went to."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, client, **kwargs):
        self.requests.append((client, json.loads(json.dumps(kwargs))))
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


class Pegasus:
    def __init__(self, sounds=None, error=None, metering=True):
        self.bodies = []
        self.sounds = sounds if sounds is not None else [
            {"start_sec": 30, "end_sec": 32, "kind": "sound", "description": "A loud bang"},
            {"start_sec": 32, "kind": "voice", "description": "A man shouts"}]
        self.error = error
        self.metering = metering

    def __call__(self, body):
        self.bodies.append(body)
        if self.error:
            raise self.error
        out = {"message": json.dumps({"sounds": self.sounds}), "stopReason": "stop"}
        if self.metering:
            out.update(inputVideoSecond=240.0, outputTokenCount=180)
        return out, {}


def images(request):
    content = request["input"][0]["content"]
    return [c for c in content if c["type"] == "input_image"]


def texts(request):
    return " ".join(c.get("text", "") for c in request["input"][0]["content"] if c["type"] == "input_text")


class Base(unittest.TestCase):
    def setUp(self):
        bedrock_fallback.reset()
        self.addCleanup(bedrock_fallback.reset)
        env = mock.patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "test-key", "BEDROCK_FALLBACK_FORCE": "true"})
        env.start()
        self.addCleanup(env.stop)
        for name in ("BEDROCK_FALLBACK_BASE_URL", "BEDROCK_REGION", "BEDROCK_FALLBACK_ENABLED", "BEDROCK_FALLBACK_COOLDOWN_SECONDS"):
            os.environ.pop(name, None)
        for p in (mock.patch.object(bedrock_fallback, "get_client", return_value=BEDROCK),):
            p.start()
            self.addCleanup(p.stop)
        self.api = FakeApi()
        p = mock.patch.multiple(va, fetch_media=self.api.fetch, _http_get_bytes=self.api.get_bytes)
        p.start()
        self.addCleanup(p.stop)

    def segment(self, script, pegasus=None, media=MEDIA, question=None, **kw):
        charged, uncharged, info = llm_usage.TurnUsage(), llm_usage.TurnUsage(), {}
        text = va.analyze_segment(OPENAI, media, 1, 235, 475, "cctv.mp4", question, charged=charged, uncharged=uncharged,
                                  create=script, sleep=lambda s: None, info=info, invoke=pegasus or Pegasus(), **kw)
        return text, charged.to_dict(), uncharged.to_dict(), info


class TimelineOnBedrockTests(Base):
    def first(self, timeline="[00:00:30] A car brakes hard.", looks=()):
        return answer(json.dumps({"timeline": timeline, "closer_looks": list(looks)}))

    def test_frames_go_as_labelled_images_in_the_user_message_at_one_a_second(self):
        script = Script(self.first())
        text, usage, _, info = self.segment(script)
        client, req = script.requests[0]
        self.assertIs(client, BEDROCK)
        self.assertEqual(req["model"], "global.openai.gpt-6.3-astra")
        self.assertFalse(req["store"])
        self.assertNotIn("tools", req)
        self.assertEqual(len(req["input"]), 1)
        self.assertEqual(req["input"][0]["role"], "user")
        imgs = images(req)
        self.assertEqual(len(imgs), 241)  # 0 to 240 s, one a second
        self.assertTrue(imgs[0]["image_url"].startswith("data:image/jpeg;base64,"))
        content = req["input"][0]["content"]
        first_image = next(i for i, c in enumerate(content) if c["type"] == "input_image")
        self.assertEqual(content[first_image - 1], {"type": "input_text", "text": "[00:00:00]"})
        # Frames were scaled down to fit 768x432 with their shape kept.
        from PIL import Image
        img = Image.open(io.BytesIO(base64.b64decode(imgs[0]["image_url"].split(",", 1)[1])))
        self.assertEqual(img.size, (768, 432))
        self.assertEqual(info["provider"], "bedrock")

    def test_the_timed_transcript_and_sound_notes_go_with_the_frames_in_the_clips_time(self):
        script = Script(self.first())
        self.segment(script)
        body = texts(script.requests[0][1])
        self.assertIn("[00:00:00] Speaker 0: Before the part.", body)  # 2 s before, kept
        self.assertIn("[00:00:30] Speaker 1: Stop the car.", body)
        self.assertNotIn("After the part", body)
        self.assertIn("[00:00:30] until [00:00:32] (sound) A loud bang", body)
        self.assertIn("[00:00:32] (voice) A man shouts", body)

    def test_the_timeline_is_marked_as_made_on_the_backup_and_moved_to_the_full_videos_time(self):
        text, _, _, info = self.segment(Script(self.first()))
        self.assertTrue(text.startswith(va.BACKUP_NOTE))
        self.assertIn("[00:04:25] A car brakes hard.", text)
        self.assertTrue(info["sound"])
        # Sound notes are kept in the full video's time, for the second look and the chat.
        self.assertEqual(info["sound_notes"], "[00:04:25] until [00:04:27] (sound) A loud bang\n[00:04:27] (voice) A man shouts")

    def test_pegasus_hears_the_small_copy_sent_in_the_request_and_is_recorded_by_seconds(self):
        pegasus = Pegasus()
        _, usage, _, _ = self.segment(Script(self.first()), pegasus)
        body = pegasus.bodies[0]
        self.assertEqual(body["mediaSource"], {"base64String": base64.b64encode(SMALL).decode("ascii")})
        self.assertNotIn("s3Location", json.dumps(body))
        self.assertTrue(body["includeMetering"])
        self.assertEqual(body["responseFormat"]["type"], "json_schema")
        self.assertIn("https://signed/small.mp4", self.api.downloads)
        rows = {r["model"]: r for r in usage["by_model"]}
        self.assertEqual(rows["bedrock/global.twelvelabs.pegasus-1-5-v1:0"]["video_seconds"], 240.0)
        self.assertEqual(rows["bedrock/global.twelvelabs.pegasus-1-5-v1:0"]["completion_tokens"], 180)
        self.assertEqual(rows["bedrock/global.twelvelabs.pegasus-1-5-v1:0"]["prompt_tokens"], 0)
        astra = rows["bedrock/global.openai.gpt-6.3-astra"]
        self.assertEqual(astra["long_context"], False)
        self.assertNotIn("video_seconds", astra)

    def test_pegasus_without_metering_is_recorded_by_the_parts_length(self):
        _, usage, _, _ = self.segment(Script(self.first()), Pegasus(metering=False))
        rows = {r["model"]: r for r in usage["by_model"]}
        self.assertEqual(rows["bedrock/global.twelvelabs.pegasus-1-5-v1:0"]["video_seconds"], 240.0)

    def test_closer_looks_send_only_the_frames_skipped_there(self):
        script = Script(self.first(looks=[{"start_seconds": 10, "end_seconds": 14, "why": "the turn"},
                                          {"start_seconds": 100, "end_seconds": 200, "why": "too long"}]),
                        answer("[00:00:11] The car turns left.\n[00:00:30] A car brakes hard."))
        text, usage, _, _ = self.segment(script)
        self.assertEqual(len(script.requests), 2)
        second = script.requests[1][1]
        labels = [c["text"] for c in second["input"][0]["content"] if c["type"] == "input_text" and c["text"].startswith("[")]
        self.assertIn("[00:00:10.5]", labels)
        self.assertNotIn("[00:00:11]", labels)  # already seen on the first pass
        # The 100 s ask is cut to 20 s: 20 new frames there, plus 4 between 10 and 14.
        self.assertEqual(len(images(second)), 4 + 20)
        self.assertIn("First timeline", texts(second))
        self.assertIn("[00:04:06] The car turns left.", text)
        self.assertEqual(usage["call_count"], 3)  # Pegasus and two Astra requests

    def test_at_most_three_closer_looks(self):
        looks = [{"start_seconds": s, "end_seconds": s + 2, "why": ""} for s in (10, 50, 90, 130, 170)]
        script = Script(self.first(looks=looks), answer("[00:00:30] x"))
        self.segment(script)
        self.assertEqual(len(images(script.requests[1][1])), 3 * 2)

    def test_no_closer_look_asked_for_means_one_request(self):
        script = Script(self.first())
        self.segment(script)
        self.assertEqual(len(script.requests), 1)

    def test_a_failed_pegasus_call_leaves_the_part_marked_without_sound(self):
        pegasus = Pegasus(error=RuntimeError("ValidationException"))
        script = Script(self.first())
        text, usage, _, info = self.segment(script, pegasus)
        self.assertTrue(text.startswith(va.BACKUP_NOTE_NO_SOUND))
        self.assertFalse(info["sound"])
        self.assertIsNone(info["sound_notes"])
        self.assertIn("(not available", texts(script.requests[0][1]))
        self.assertNotIn("bedrock/global.twelvelabs.pegasus-1-5-v1:0", [r["model"] for r in usage["by_model"]])

    def test_a_small_copy_over_pegasuss_limit_is_not_sent(self):
        self.api.small = b"x" * (va.VIDEO_PEGASUS_MAX_B64_BYTES)
        pegasus = Pegasus()
        _, _, _, info = self.segment(Script(self.first()), pegasus)
        self.assertEqual(pegasus.bodies, [])
        self.assertFalse(info["sound"])

    def test_a_video_without_sound_skips_pegasus(self):
        pegasus = Pegasus()
        self.segment(Script(self.first()), pegasus, media={**MEDIA, "has_audio": False})
        self.assertEqual(pegasus.bodies, [])

    def test_pegasus_runs_once_when_the_timeline_is_retried(self):
        pegasus = Pegasus()
        script = Script(answer("not json"), self.first())
        _, usage, uncharged, _ = self.segment(script, pegasus)
        self.assertEqual(len(pegasus.bodies), 1)
        # The bad answer's request is uncharged; Pegasus is charged once.
        self.assertEqual(uncharged["call_count"], 1)
        rows = {r["model"]: r for r in usage["by_model"]}
        self.assertEqual(rows["bedrock/global.twelvelabs.pegasus-1-5-v1:0"]["calls"], 1)

    def test_a_long_part_is_priced_at_the_long_context_rate(self):
        script = Script(answer(json.dumps({"timeline": "[00:00:01] x", "closer_looks": []}), input_tokens=300_000))
        _, usage, _, _ = self.segment(script)
        rows = {r["model"]: r for r in usage["by_model"]}
        self.assertTrue(rows["bedrock/global.openai.gpt-6.3-astra"]["long_context"])


class SwitchTests(Base):
    def setUp(self):
        super().setUp()
        os.environ.pop("BEDROCK_FALLBACK_FORCE", None)

    def test_out_of_credits_partway_restarts_the_part_on_bedrock(self):
        read = {"type": "video_read_call", "call_id": "c1", "execution": "client", "status": "completed",
                "video_id": "seg-1", "start_seconds": 0, "end_seconds": 2, "modalities": ["frames"]}
        opened = {"model": "gpt-6.3-astra", "status": "completed", "output": [read],
                  "usage": {"input_tokens": 500, "output_tokens": 20}}
        script = Script(opened, out_of_credits(),
                        answer(json.dumps({"timeline": "[00:00:01] x", "closer_looks": []})))
        text, usage, _, info = self.segment(script)
        self.assertIs(script.requests[0][0], OPENAI)
        self.assertIs(script.requests[1][0], OPENAI)
        self.assertIs(script.requests[2][0], BEDROCK)
        self.assertEqual(info["provider"], "bedrock")
        models = {r["model"] for r in usage["by_model"]}
        self.assertIn("gpt-6.3-astra", models)  # what OpenAI spent before it ran out stays recorded
        self.assertIn("bedrock/global.openai.gpt-6.3-astra", models)
        # And the next part goes straight to Bedrock for the next 5 minutes.
        self.assertTrue(bedrock_fallback.should_skip_openai(OPENAI))

    def test_an_ordinary_rate_limit_stays_on_openai(self):
        script = Script(rate_limited(), answer("[00:00:01] A car.", model="gpt-6.3-astra"))
        text, _, _, info = self.segment(script)
        self.assertTrue(all(c is OPENAI for c, _ in script.requests))
        self.assertEqual(info["provider"], "openai")
        self.assertFalse(text.startswith("(Made on the backup"))

    def test_openai_answers_as_before_when_it_has_credits(self):
        script = Script(answer("[00:00:01] A car.", model="gpt-6.3-astra"))
        _, _, _, info = self.segment(script)
        self.assertEqual(script.requests[0][1]["tools"], [{"type": "video_read", "execution": "client"}])
        self.assertEqual(info["provider"], "openai")


class QuestionTests(Base):
    def test_a_question_naming_a_time_looks_at_thirty_seconds_around_it_with_stored_sound_notes(self):
        media = {**MEDIA, "sound_notes": "[00:04:25] (sound) A loud bang"}
        pegasus = Pegasus()
        script = Script(answer("At [00:00:30] the car brakes."))
        text, _, _, _ = self.segment(script, pegasus, media=media, question="What happens at 4:25?")
        req = script.requests[0][1]
        labels = [c["text"] for c in req["input"][0]["content"] if c["type"] == "input_text" and c["text"].startswith("[")]
        self.assertEqual(labels[0], "[00:00:15]")
        self.assertEqual(len(images(req)), 61)  # 15 s to 45 s, every saved frame
        self.assertIn("[00:00:30] (sound) A loud bang", texts(req))
        self.assertEqual(pegasus.bodies, [])
        self.assertIn("At [00:04:25] the car brakes.", text)

    def test_a_question_without_a_time_looks_at_the_part_at_one_a_second(self):
        script = Script(answer("No one is hurt."))
        self.segment(script, question="Is anyone hurt?")
        self.assertEqual(len(images(script.requests[0][1])), 241)


class FinalOnBedrockTests(Base):
    def test_text_steps_and_second_looks_run_on_bedrock(self):
        final = answer("\n".join(f"## {p}\n..." for p in va._FINAL_PARTS))
        draft = answer(json.dumps({"analysis": "## Summary\nx", "key_moments": [{"at_sec": 265, "what": "the bang"}]}))
        look = answer("A car brakes at [00:00:30].")
        script = Script(draft, look, final)
        media = {**MEDIA, "sound_notes": "[00:04:25] (sound) A loud bang"}
        charged, uncharged = llm_usage.TurnUsage(), llm_usage.TurnUsage()
        out = va.final_analysis(OPENAI, [{"index": 1, "start_sec": 235, "end_sec": 475,
                                          "timeline": va.BACKUP_NOTE + "\n\n[00:04:25] x"}],
                                "transcript", "case", [media], "cctv.mp4", charged=charged, uncharged=uncharged,
                                create=script, sleep=lambda s: None)
        self.assertIn("Gaps and limits", out)
        self.assertTrue(all(c is BEDROCK for c, _ in script.requests))
        self.assertIn("Made on the backup", script.requests[0][1]["instructions"])
        second = script.requests[1][1]
        self.assertEqual(len(images(second)), 41)  # 20 s around the moment, 2 a second
        self.assertIn("(sound) A loud bang", texts(second))
        self.assertIn("At [00:04:25]: (Made on the backup", script.requests[2][1]["input"][0]["content"][0]["text"])


class HelperTests(unittest.TestCase):
    def test_lines_between_keeps_a_range_in_the_clips_time(self):
        text = "[00:03:53] a\n[00:04:00] b until [00:04:02]\nno time\n[00:08:00] c"
        self.assertEqual(va.lines_between(text, 235, 0, 240), "[00:00:00] a\n[00:00:05] b until [00:00:07]")
        self.assertEqual(va.lines_between(text, 235, 4, 10), "[00:00:05] b until [00:00:07]")

    def test_frame_labels_show_tenths_between_seconds(self):
        self.assertEqual(va.frame_label(71.5), "[00:01:11.5]")
        self.assertEqual(va.frame_label(72), "[00:01:12]")
        self.assertEqual(va.shift_timestamps("[00:01:11.5] x", 10), "[00:01:21] x")

    def test_video_seconds_ride_on_their_own_by_model_row_and_merge(self):
        a, b = llm_usage.TurnUsage(), llm_usage.TurnUsage()
        a.add_video("bedrock/global.twelvelabs.pegasus-1-5-v1:0", 240, 180)
        b.add_video("bedrock/global.twelvelabs.pegasus-1-5-v1:0", 12.5, 20)
        b.add({"input_tokens": 10, "output_tokens": 2}, "gpt-6.3-astra", long_context=False)
        a.merge(b)
        rows = {r["model"]: r for r in a.to_dict()["by_model"]}
        peg = rows["bedrock/global.twelvelabs.pegasus-1-5-v1:0"]
        self.assertEqual((peg["video_seconds"], peg["completion_tokens"], peg["calls"], peg["prompt_tokens"]), (252.5, 200, 2, 0))
        self.assertNotIn("video_seconds", rows["gpt-6.3-astra"])

    def test_pegasus_is_called_on_bedrock_runtimes_invoke_endpoint(self):
        with mock.patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "k"}):
            os.environ.pop("BEDROCK_FALLBACK_BASE_URL", None)
            os.environ.pop("BEDROCK_REGION", None)
            self.assertEqual(va._bedrock_runtime_url(), "https://bedrock-runtime.ap-southeast-1.amazonaws.com")
            seen = {}

            class Resp:
                headers = {"X-Amzn-Bedrock-Output-Token-Count": "5"}

                def read(self):
                    return b'{"message": "{}", "stopReason": "stop"}'

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            def urlopen(req, timeout=None):
                seen.update(url=req.full_url, auth=req.get_header("Authorization"), method=req.get_method())
                return Resp()

            with mock.patch.object(va.urllib.request, "urlopen", urlopen):
                body, headers = va._pegasus_invoke({"x": 1})
        self.assertEqual(seen["url"], "https://bedrock-runtime.ap-southeast-1.amazonaws.com/model/global.twelvelabs.pegasus-1-5-v1%3A0/invoke")
        self.assertEqual(seen["auth"], "Bearer k")
        self.assertEqual(seen["method"], "POST")
        self.assertEqual(headers["x-amzn-bedrock-output-token-count"], "5")


class EndpointTests(Base):
    def test_segment_endpoint_reports_the_provider_and_sound_notes(self):
        script = Script(answer(json.dumps({"timeline": "[00:00:30] x", "closer_looks": []})))
        req = srv.AnalyzeVideoSegmentRequest(media=MEDIA, index=1, start_sec=235, end_sec=475, filename="cctv.mp4")
        pegasus = Pegasus()
        with mock.patch.object(va, "create_response", script), mock.patch.object(va, "_pegasus_invoke", pegasus), \
                mock.patch.object(srv._context, "openai_api_key", "k"), \
                mock.patch.object(srv, "make_openai_client", lambda **kw: OPENAI):
            out = asyncio.run(srv.analyze_video_segment(req))
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["provider"], "bedrock")
        self.assertTrue(out["sound"])
        self.assertIn("(sound) A loud bang", out["sound_notes"])
        self.assertTrue(out["timeline"].startswith(va.BACKUP_NOTE))
        self.assertIn("bedrock/global.twelvelabs.pegasus-1-5-v1:0", [r["model"] for r in out["usage"]["by_model"]])


if __name__ == "__main__":
    unittest.main()
