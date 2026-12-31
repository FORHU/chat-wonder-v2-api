"""Video analysis on gpt-6.3-astra (video_analysis.py, the two endpoints and analyze_case_video).

The OpenAI client and ilovelawyer-api's media route are mocked: no live call, no S3, no video file.
Frames arrive as presigned links from ilovelawyer-api and go to the model as data URLs.
"""

import asyncio
import base64
import io
import json
import os
import unittest
from unittest import mock

import llm_usage
import the_server as srv
import video_analysis as va

srv._load_user_functions(overwrite_globals=True)


def _jpeg(width=64, height=36):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (width, height), (10, 20, 30)).save(out, format="JPEG")
    return out.getvalue()


JPEG = _jpeg()
AUDIO = b"fake-m4a"

MEDIA = {"case_document_id": "doc-1", "segment_index": 1, "start_sec": 235.0, "end_sec": 475.0,
         "frame_count": 480, "fps": 2, "has_audio": True}


class FakeApi:
    """ilovelawyer-api's media route: frames at 2 a second over the part, each a presigned link."""

    def __init__(self):
        self.calls = []

    def fetch(self, doc_id, index, from_sec, to_sec):
        self.calls.append((doc_id, index, round(from_sec, 3), round(to_sec, 3)))
        frames = []
        t = 235.0
        while t <= 475.0:
            if from_sec - 1e-9 <= t <= to_sec + 1e-9:
                frames.append({"atSec": t, "url": f"https://signed/frame?t={t}"})
            t += 0.5
        return {"frames": frames, "audioUrl": "https://signed/audio.m4a", "fps": 2}

    def get_bytes(self, url):
        return AUDIO if "audio" in url else JPEG


def response(output=None, text=None, status="completed", input_tokens=1000, output_tokens=100):
    items = list(output or [])
    if text is not None:
        items.append({"type": "message", "content": [{"type": "output_text", "text": text}]})
    return {"model": va.VIDEO_MODEL, "status": status, "output": items,
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens,
                      "input_tokens_details": {"cached_tokens": 0}}}


def read_call(start, end, call_id="call_1", modalities=("frames", "audio"), fps=2, size=None):
    return {"type": "video_read_call", "id": "vrc", "call_id": call_id, "execution": "client", "status": "completed",
            "video_id": "seg-1", "start_seconds": start, "end_seconds": end, "modalities": list(modalities),
            "frames": {"fps": fps, **({"size": size} if size else {})}}


class Scripted:
    """create_response stand-in: answers each request with the next scripted response (or raises it)."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.requests = []

    def __call__(self, client, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class HttpError(Exception):
    def __init__(self, status, message="error"):
        super().__init__(message)
        self.status_code = status
        self.response = None


def patched(api):
    return mock.patch.multiple(va, fetch_media=api.fetch, _http_get_bytes=api.get_bytes)


class SegmentTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi()

    def run_segment(self, script, question=None, **kw):
        charged, uncharged = llm_usage.TurnUsage(), llm_usage.TurnUsage()
        with patched(self.api):
            text = va.analyze_segment(object(), MEDIA, 1, 235, 475, "cctv.mp4", question,
                                      charged=charged, uncharged=uncharged, create=script, sleep=lambda s: None, **kw)
        return text, charged.to_dict(), uncharged.to_dict()

    def test_always_gpt_6_3_astra_in_client_mode_and_never_stored_at_openai(self):
        script = Scripted(response(text="[00:00:05] A car stops."))
        self.run_segment(script)
        req = script.requests[0]
        self.assertEqual(req["model"], "gpt-6.3-astra")
        self.assertEqual(req["tools"], [{"type": "video_read", "execution": "client"}])
        self.assertEqual(req["input"][0]["content"][0],
                         {"type": "input_video_reference", "execution": "client", "video_id": "seg-1"})
        self.assertFalse(req["store"])

    def test_answers_a_read_with_the_parts_frames_from_presigned_links_and_shifts_times(self):
        script = Scripted(
            response([read_call(0, 2)]),
            response(text="[00:00:01] A red car stops at the gate.\n[00:01:30] A man (on-screen clock 14:03:22) walks in."),
        )
        text, _, _ = self.run_segment(script)
        # Times move from the clip's own (part 2 starts at 3:55) to the full video's.
        self.assertIn("[00:03:56] A red car stops", text)
        self.assertIn("[00:05:25] A man (on-screen clock 14:03:22)", text)
        # The media route is asked in the full video's seconds; end_seconds is exclusive.
        self.assertEqual(self.api.calls[0], ("doc-1", 1, 235.0, 236.999))
        out = script.requests[1]["input"][-1]
        self.assertEqual(out["type"], "video_read_call_output")
        self.assertEqual(out["call_id"], "call_1")
        frames = out["output"]["frames"]
        self.assertEqual([f["timestamp_seconds"] for f in frames], [0.0, 0.5, 1.0, 1.5])
        self.assertTrue(frames[0]["image_url"].startswith("data:image/jpeg;base64,"))
        # The part's sound goes with a read from its start.
        self.assertEqual(out["output"]["audio"]["start_seconds"], 0)
        self.assertEqual(base64.b64decode(out["output"]["audio"]["audio_url"].split(",", 1)[1]), AUDIO)
        # Stateless: the model's own output goes back in before our result.
        self.assertEqual(script.requests[1]["input"][1]["type"], "video_read_call")

    def test_a_read_later_in_the_part_gets_frames_but_never_sound_that_starts_elsewhere(self):
        script = Scripted(response([read_call(60, 61)]), response(text="[00:01:00] ok"))
        self.run_segment(script)
        out = script.requests[1]["input"][-1]["output"]
        self.assertEqual([f["timestamp_seconds"] for f in out["frames"]], [60.0, 60.5])
        self.assertNotIn("audio", out)

    def test_resizes_frames_to_the_size_the_model_asks_for(self):
        from PIL import Image

        script = Scripted(response([read_call(0, 1, size={"width": 32, "height": 18})]), response(text="[00:00:00] ok"))
        self.run_segment(script)
        url = script.requests[1]["input"][-1]["output"]["frames"][0]["image_url"]
        self.assertEqual(Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).size, (32, 18))

    def test_spends_no_more_frames_than_the_budget(self):
        script = Scripted(response([read_call(0, 240)]), response([read_call(0, 10, "call_2")]), response(text="[00:00:00] ok"))
        with mock.patch.object(va, "VIDEO_READ_MAX_FRAMES_PER_CALL", 6):
            self.run_segment(script)
        self.assertEqual(len(script.requests[1]["input"][-1]["output"]["frames"]), 6)
        self.assertIn("budget", script.requests[2]["input"][-1]["output"])

    def test_answers_a_metadata_request_with_the_parts_length_and_size(self):
        meta = {"type": "video_metadata_call", "call_id": "call_meta", "execution": "client", "video_id": "seg-1"}
        script = Scripted(response([meta]), response(text="[00:00:00] ok"))
        self.run_segment(script)
        out = script.requests[1]["input"][-1]
        self.assertEqual(out["type"], "video_metadata_call_output")
        self.assertEqual(out["output"], {"duration_seconds": 240.0, "width": 64, "height": 36, "source_fps": 2.0, "has_audio": True})

    def test_a_question_is_answered_from_the_part(self):
        script = Scripted(response(text="[00:00:10] The driver opens the door."))
        text, _, _ = self.run_segment(script, question="what does the driver do?")
        self.assertIn("Question: what does the driver do?", script.requests[0]["input"][0]["content"][1]["text"])
        self.assertIn("[00:04:05] The driver opens the door.", text)

    def test_each_request_is_priced_at_its_own_tier(self):
        script = Scripted(response([read_call(0, 2)], input_tokens=100_000), response(text="[00:00:00] ok", input_tokens=300_000))
        _, charged, _ = self.run_segment(script)
        rows = {(r["long_context"], r["prompt_tokens"]) for r in charged["by_model"]}
        self.assertEqual(rows, {(False, 100_000), (True, 300_000)})
        self.assertEqual(charged["model"], "gpt-6.3-astra")

    def test_retries_a_429_then_succeeds(self):
        script = Scripted(HttpError(429), response(text="[00:00:00] ok"))
        text, charged, uncharged = self.run_segment(script)
        self.assertIn("ok", text)
        self.assertEqual(charged["call_count"], 1)
        self.assertEqual(uncharged["call_count"], 0)

    def test_an_empty_or_cut_off_answer_is_retried_and_not_charged(self):
        script = Scripted(response(text=""), response(text="half", status="incomplete"), response(text="[00:00:00] ok"))
        _, charged, uncharged = self.run_segment(script)
        self.assertEqual(charged["call_count"], 1)
        self.assertEqual(uncharged["call_count"], 2)

    def test_an_exhausted_budget_is_retry_later_not_a_failure(self):
        script = Scripted(*[HttpError(503)] * va.VIDEO_RETRY_MAX)
        with self.assertRaises(va.RetryLater) as ctx:
            self.run_segment(script)
        self.assertTrue(ctx.exception.retry_after_s > 0)

    def test_no_access_to_the_model_is_permanent(self):
        with self.assertRaises(va.PermanentFailure):
            self.run_segment(Scripted(HttpError(404, "model not found")))


class FinalAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi()
        self.timelines = [
            {"index": 0, "start_sec": 0, "end_sec": 240, "timeline": "[00:00:10] A red car arrives."},
            {"index": 1, "start_sec": 235, "end_sec": 475, "timeline": "[00:04:10] The driver gets out."},
        ]
        self.media = [dict(MEDIA, segment_index=0, start_sec=0.0, end_sec=240.0), MEDIA]

    def draft(self, moments):
        return response(text=json.dumps({"analysis": "## Summary\nA car arrives.", "key_moments": moments}))

    def final_text(self):
        return response(text="\n".join(f"## {p}\n..." for p in va._FINAL_PARTS))

    def run_final(self, script):
        charged, uncharged = llm_usage.TurnUsage(), llm_usage.TurnUsage()
        with patched(self.api):
            text = va.final_analysis(object(), self.timelines, "Stop!", "Road accident case", self.media, "cctv.mp4",
                                     charged=charged, uncharged=uncharged, create=script, sleep=lambda s: None)
        return text, charged.to_dict()

    def test_drafts_looks_again_at_each_key_moment_and_checks_timestamps(self):
        script = Scripted(
            self.draft([{"at_sec": 250, "what": "the driver gets out"}]),
            response(text="[00:00:15] The driver gets out and looks at the bumper."),
            self.final_text(),
        )
        text, charged = self.run_final(script)
        for part in va._FINAL_PARTS:
            self.assertIn(part, text)
        # The second look reads the part that holds 0:04:10, at its own time (0:00:15 in part 2).
        self.assertEqual(script.requests[1]["input"][0]["content"][0]["video_id"], "seg-1")
        self.assertIn("[00:00:15]", script.requests[1]["input"][0]["content"][1]["text"])
        check = script.requests[2]["input"][0]["content"][0]["text"]
        self.assertIn("At [00:04:10]: [00:04:10] The driver gets out", check)
        self.assertIn("(unconfirmed)", check)
        self.assertEqual(charged["call_count"], 3)
        self.assertTrue(all(r["model"] == "gpt-6.3-astra" for r in script.requests))

    def test_groups_long_timelines_into_chapters_first(self):
        script = Scripted(response(text="Chapter 1"), response(text="Chapter 2"), self.draft([]), self.final_text())
        with mock.patch.object(va, "VIDEO_FINAL_TIMELINE_CHARS", 50):
            self.run_final(script)
        self.assertEqual(len(script.requests), 4)
        self.assertIn("Chapter 1\n\nChapter 2", script.requests[2]["input"][0]["content"][0]["text"])

    def test_a_draft_that_isnt_json_is_retried(self):
        script = Scripted(response(text="not json"), self.draft([]), self.final_text())
        self.run_final(script)
        self.assertEqual(len(script.requests), 3)


class PickSegmentsTests(unittest.TestCase):
    TIMELINES = [
        {"index": 0, "start_sec": 0, "end_sec": 240, "timeline": "[00:00:10] A red car arrives at the gate."},
        {"index": 1, "start_sec": 235, "end_sec": 475, "timeline": "[00:04:10] A man walks a dog past the shop."},
        {"index": 2, "start_sec": 470, "end_sec": 600, "timeline": "[00:08:00] Rain starts. The gate closes."},
    ]

    def test_picks_the_part_that_holds_the_asked_about_moment_first(self):
        self.assertEqual(va.pick_segments(self.TIMELINES, "what happens at 8:05?")[0], 2)

    def test_otherwise_ranks_parts_by_what_the_question_asks_about(self):
        self.assertEqual(va.pick_segments(self.TIMELINES, "where does the dog go?")[0], 1)


class OnceTests(unittest.TestCase):
    def test_a_repeat_gets_the_same_result_and_reports_no_usage(self):
        calls = []

        def work():
            calls.append(1)
            turn = llm_usage.TurnUsage()
            turn.add({"input_tokens": 10, "output_tokens": 1}, va.VIDEO_MODEL, long_context=False)
            return {"status": "ok", "timeline": "t", "usage": turn.to_dict()}

        first = va.run_once("job-1:once", work)
        again = va.run_once("job-1:once", work)
        self.assertEqual(len(calls), 1)
        self.assertEqual(again["timeline"], "t")
        self.assertEqual(first["usage"]["call_count"], 1)
        self.assertEqual(again["usage"]["call_count"], 0)

    def test_a_failed_request_is_not_kept(self):
        va.run_once("job-1:failed", lambda: {"status": "retry_later"})
        self.assertNotIn("job-1:failed", va._done)


class ReviewFixTests(unittest.TestCase):
    """The fixes from the review of chat-wonder PR 225."""

    def setUp(self):
        self.api = FakeApi()

    def segment(self, script, question=None, **kw):
        charged, uncharged = llm_usage.TurnUsage(), llm_usage.TurnUsage()
        with patched(self.api):
            text = va.analyze_segment(object(), MEDIA, 1, 235, 475, "cctv.mp4", question,
                                      charged=charged, uncharged=uncharged, create=script, sleep=lambda s: None, **kw)
        return text, charged.to_dict()

    def test_a_chat_question_names_full_video_times_and_the_model_gets_clip_time(self):
        script = Scripted(response(text="[00:00:15] The driver opens the door."))
        text, _ = self.segment(script, question="what does the driver do at 4:10?")
        prompt = script.requests[0]["input"][0]["content"][1]["text"]
        self.assertIn("[00:00:15] of this clip (4:10 in the full video)", prompt)
        self.assertIn("[00:04:10] The driver opens the door.", text)

    def test_a_time_outside_the_clip_is_marked_so(self):
        self.assertIn("outside this clip", va.question_in_clip_time("and at 9:00?", 235, 475))

    def test_an_ordinary_error_still_charges_what_the_attempt_spent(self):
        charged, uncharged = llm_usage.TurnUsage(), llm_usage.TurnUsage()

        def step(turn):
            turn.add({"input_tokens": 500, "output_tokens": 10}, va.VIDEO_MODEL, long_context=False)
            raise ValueError("frame link expired")

        with self.assertRaises(ValueError):
            va.with_retries(step, charged, uncharged, sleep=lambda s: None)
        self.assertEqual(charged.to_dict()["call_count"], 1)

    def test_a_retry_never_comes_sooner_than_retry_after(self):
        waits, tries = [], []

        def step(turn):
            tries.append(1)
            if len(tries) == 1:
                raise va.RetryLater("429", 20)
            return "ok"

        va.with_retries(step, llm_usage.TurnUsage(), llm_usage.TurnUsage(), sleep=waits.append, budget_s=600)
        self.assertGreaterEqual(waits[0], 20)

    def test_reads_stop_before_a_round_would_pass_the_ceiling(self):
        script = Scripted(response([read_call(0, 2)], input_tokens=va.VIDEO_READ_ROUND_INPUT_CEILING),
                          response(text="[00:00:01] A car."))
        self.segment(script)
        self.assertEqual(script.requests[1]["input"][-1]["output"],
                         "You have read enough of this clip. Finish your answer now.")

    def test_a_look_past_its_deadline_makes_no_request(self):
        import time as _time

        script = Scripted(response(text="never"))
        with self.assertRaises(va.RetryLater):
            self.segment(script, question="at 4:10?", max_attempts=1, deadline=_time.monotonic() - 1)
        self.assertEqual(script.requests, [])

    def test_a_replay_carries_the_first_runs_usage_apart(self):
        def work():
            turn = llm_usage.TurnUsage()
            turn.add({"input_tokens": 10, "output_tokens": 1}, va.VIDEO_MODEL, long_context=False)
            return {"status": "ok", "timeline": "t", "usage": turn.to_dict()}

        va.run_once("job-2:replay", work)
        again = va.run_once("job-2:replay", work)
        self.assertTrue(again["replayed"])
        self.assertEqual(again["usage"]["call_count"], 0)
        self.assertEqual(again["replayed_usage"]["call_count"], 1)


class FinalReviewFixTests(FinalAnalysisTests):
    def test_key_moments_that_are_not_objects_are_skipped(self):
        script = Scripted(self.draft([250, 410]), self.final_text())
        text, _ = self.run_final(script)
        self.assertEqual(len(script.requests), 2)
        self.assertIn("Summary", text)

    def test_a_part_that_cant_be_looked_at_again_doesnt_fail_the_video(self):
        script = Scripted(self.draft([{"at_sec": 250, "what": "x"}]), va.PermanentFailure("no frames"), self.final_text())
        text, _ = self.run_final(script)
        self.assertIn("the closer look did not finish", script.requests[-1]["input"][0]["content"][0]["text"])
        self.assertIn("Summary", text)

    def test_a_part_sent_without_frame_count_is_still_looked_at(self):
        self.media = [{k: v for k, v in m.items() if k != "frame_count"} for m in self.media]
        script = Scripted(self.draft([{"at_sec": 250, "what": "x"}]),
                          response(text="[00:00:15] The driver gets out."), self.final_text())
        self.run_final(script)
        self.assertEqual(len(script.requests), 3)


class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.api = FakeApi()

    def test_segment_endpoint_returns_the_timeline_and_usage(self):
        script = Scripted(response(text=""), response(text="[00:00:01] A car."))
        req = srv.AnalyzeVideoSegmentRequest(media=MEDIA, index=1, start_sec=235, end_sec=475, filename="cctv.mp4",
                                             idempotency_key="job-9:1")
        with patched(self.api), mock.patch.object(va, "create_response", script), \
                mock.patch.object(srv._context, "openai_api_key", "k"), mock.patch.object(va.time, "sleep", lambda s: None):
            out = asyncio.run(srv.analyze_video_segment(req))
        self.assertEqual(out["status"], "ok")
        self.assertEqual(out["timeline"], "[00:03:56] A car.")
        self.assertEqual(out["model"], "gpt-6.3-astra")
        self.assertEqual(out["usage"]["call_count"], 1)
        self.assertEqual(out["uncharged_usage"]["call_count"], 1)
        self.assertEqual(out["usage"]["by_model"][0]["long_context"], False)

    def test_segment_endpoint_answers_retry_later_rather_than_an_error(self):
        script = Scripted(*[HttpError(500)] * va.VIDEO_RETRY_MAX)
        req = srv.AnalyzeVideoSegmentRequest(media=MEDIA, index=1, start_sec=235, end_sec=475)
        with patched(self.api), mock.patch.object(va, "create_response", script), \
                mock.patch.object(srv._context, "openai_api_key", "k"), mock.patch.object(va.time, "sleep", lambda s: None):
            out = asyncio.run(srv.analyze_video_segment(req))
        self.assertEqual(out["status"], "retry_later")
        self.assertGreater(out["retry_after_s"], 0)

    def test_final_endpoint_returns_the_analysis(self):
        final = response(text="\n".join(f"## {p}\n..." for p in va._FINAL_PARTS))
        script = Scripted(response(text=json.dumps({"analysis": "## Summary\nx", "key_moments": []})), final)
        req = srv.FinalVideoAnalysisRequest(timelines=[{"index": 0, "start_sec": 0, "end_sec": 240, "timeline": "[00:00:01] x"}],
                                            transcript="", case_context="", segments_media=[MEDIA], filename="cctv.mp4")
        with mock.patch.object(va, "create_response", script), mock.patch.object(srv._context, "openai_api_key", "k"):
            out = asyncio.run(srv.final_video_analysis(req))
        self.assertEqual(out["status"], "ok")
        self.assertIn("Gaps and limits", out["analysis"])


class ChatToolTests(unittest.TestCase):
    def test_offered_to_the_legal_personas_but_never_to_intake(self):
        for tag in ("[legal ai] q", "[legal ai uk] q"):
            _p, _c, tools, _a = srv.process_persona(tag)
            self.assertIn("analyze_case_video", {t["function"]["name"] for t in tools})
        _p, _c, tools, _a = srv.process_persona("[intake] hello")
        self.assertNotIn("analyze_case_video", {t["function"]["name"] for t in tools})

    def test_resolves_the_handle_and_refuses_a_document_outside_the_case(self):
        sid = "video-tool-scope"
        state = srv.ChatState()
        state.allowed_case_document_ids = {"doc-1"}
        state.doc_id_by_handle = {"F3": "doc-1"}
        srv._context.sessions[sid] = state
        seen = []
        try:
            with mock.patch.dict(srv.__dict__, {"analyze_case_video": lambda **kw: seen.append(kw) or {"success": True}}):
                srv.execute_function_call({"name": "analyze_case_video", "arguments": json.dumps({"case_document_id": "F3", "question": "q"})}, session_id=sid)
                out = srv.execute_function_call({"name": "analyze_case_video", "arguments": json.dumps({"case_document_id": "other", "question": "q"})}, session_id=sid)
        finally:
            srv._context.sessions.pop(sid, None)
        self.assertEqual(seen, [{"case_document_id": "doc-1", "question": "q"}])
        self.assertIn("out_of_scope", json.dumps(out))

    def _tool(self, segments_payload, script):
        import resources.functions.user_functions as uf

        api = FakeApi()
        with mock.patch.dict("os.environ", {"ILOVELAWYER_API_BASE": "https://api", "CHAT_WONDER_API_KEY": "k", "OPENAI_API_KEY": "k"}), \
                mock.patch.object(uf, "_http_get_json", lambda url, headers=None: segments_payload), \
                mock.patch.object(uf, "make_openai_client", lambda **kw: object()), \
                patched(api), mock.patch.object(va, "create_response", script):
            return uf.analyze_case_video("doc-1", "what does the driver do at 4:10?")

    def test_looks_again_at_the_part_the_question_is_about(self):
        payload = {"status": "DONE", "analysisReady": True, "segments": [
            {"index": 0, "startSec": 0, "endSec": 240, "timeline": "[00:00:10] A red car arrives.", "media": dict(MEDIA, segment_index=0, start_sec=0.0, end_sec=240.0)},
            {"index": 1, "startSec": 235, "endSec": 475, "timeline": "[00:04:10] The driver gets out.", "media": MEDIA},
        ]}
        out = self._tool(payload, Scripted(response(text="[00:00:15] The driver opens the door."), response(text="[00:00:01] x")))
        self.assertTrue(out["success"])
        self.assertEqual(out["parts"][0]["part"], 2)
        self.assertEqual(out["parts"][0]["closer_look"], "[00:04:10] The driver opens the door.")

    def test_on_a_lawyers_chosen_tier_answers_from_the_stored_timelines(self):
        import tier_routing

        payload = {"status": "DONE", "analysisReady": True, "segments": [
            {"index": 1, "startSec": 235, "endSec": 475, "timeline": "[00:04:10] The driver gets out.", "media": MEDIA},
        ]}
        script = Scripted()
        with mock.patch.object(tier_routing, "active", lambda: True):
            out = self._tool(payload, script)
        self.assertEqual(script.requests, [])
        self.assertIn("model setting", out["parts"][0]["note"])

    def test_a_video_with_no_parts_answers_from_the_transcript(self):
        out = self._tool({"status": None, "analysisReady": False, "segments": []}, Scripted())
        self.assertTrue(out["success"])
        self.assertIn("transcript", out["message"])
        self.assertEqual(out["parts"], [])

    def test_a_failed_closer_look_falls_back_to_the_stored_timeline_without_retrying(self):
        payload = {"status": "RUNNING", "analysisReady": False, "segments": [
            {"index": 1, "startSec": 235, "endSec": 475, "timeline": "[00:04:10] The driver gets out.", "media": MEDIA},
        ]}
        script = Scripted(response(text=""))
        out = self._tool(payload, script)
        self.assertEqual(len(script.requests), 1)
        self.assertIn("stored timeline", out["parts"][0]["note"])
        self.assertIn("still being prepared", out["message"])


if __name__ == "__main__":
    unittest.main()


class CallingApiTests(unittest.TestCase):
    """One Chat Wonder serves dev and production: a part's frames are read back from the API that
    sent it, when that is an allowed ilovelawyer address."""

    def test_only_https_ilovelawyer_addresses_are_allowed(self):
        self.assertEqual(va.allowed_api_base("https://api.ilovelawyer.com"), "https://api.ilovelawyer.com")
        self.assertEqual(va.allowed_api_base("https://API.ilovelawyer.com/"), "https://api.ilovelawyer.com")
        self.assertEqual(va.allowed_api_base("https://ilovelawyer.com"), "https://ilovelawyer.com")
        for bad in (None, "", "http://api.ilovelawyer.com", "https://api.ilovelawyer.com.evil.example",
                    "https://evilovelawyer.com", "https://user@api.ilovelawyer.com", "https://api.ilovelawyer.com:8443",
                    "https://api.ilovelawyer.com/x", "https://api.ilovelawyer.com/?a=1", 42):
            self.assertIsNone(va.allowed_api_base(bad), bad)

    def _media(self, **extra):
        return {"case_document_id": "doc-1", "segment_index": 0, "start_sec": 0, "end_sec": 10,
                "frame_count": 20, "fps": 2, "has_audio": False, **extra}

    def test_frames_come_from_the_api_that_sent_the_part(self):
        seen = []

        def fake_get_json(url, headers):
            seen.append(url)
            return {"frames": []}

        with mock.patch.object(va, "_http_get_json", fake_get_json), \
                mock.patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "https://dev-api.example", "CHAT_WONDER_API_KEY": "k"}):
            va.Clip(self._media(api_base="https://api.ilovelawyer.com"))._fetch("doc-1", 0, 0, 1)
            va.Clip(self._media())._fetch("doc-1", 0, 0, 1)
            va.Clip(self._media(api_base="https://evil.example"))._fetch("doc-1", 0, 0, 1)
        self.assertTrue(seen[0].startswith("https://api.ilovelawyer.com/api/v1/case-document/doc-1/"))
        self.assertTrue(seen[1].startswith("https://dev-api.example/api/v1/case-document/doc-1/"))
        self.assertTrue(seen[2].startswith("https://dev-api.example/api/v1/case-document/doc-1/"))
