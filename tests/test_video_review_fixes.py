"""Video analysis: spend that must be counted, and answers that must not be lost (review of PR 225,
on feat/video-analysis-lambda). The OpenAI client and ilovelawyer-api's media route are mocked."""

import time
import unittest
from unittest import mock

import llm_usage
import video_analysis as va
from tests.test_video_analysis import MEDIA, FakeApi, Scripted, patched, read_call, response


class RetryTests(unittest.TestCase):
    def test_never_comes_back_before_the_providers_retry_after(self):
        waits = []
        attempts = iter([va.RetryLater("429", retry_after_s=30), "ok"])

        def step(turn):
            value = next(attempts)
            if isinstance(value, Exception):
                raise value
            return value

        with mock.patch.object(va.random, "random", return_value=0.0):
            va.with_retries(step, llm_usage.TurnUsage(), llm_usage.TurnUsage(), sleep=waits.append, budget_s=600)
        self.assertEqual(waits, [30])

    def test_an_unexpected_error_still_counts_the_calls_already_made(self):
        charged = llm_usage.TurnUsage()

        def step(turn):
            turn.add({"input_tokens": 5000, "output_tokens": 10}, va.VIDEO_MODEL, long_context=False)
            raise KeyError("url")

        with self.assertRaises(KeyError):
            va.with_retries(step, charged, llm_usage.TurnUsage(), sleep=lambda s: None)
        self.assertEqual(charged.to_dict()["call_count"], 1)


class ReadLimitTests(unittest.TestCase):
    def run_segment(self, script):
        with patched(FakeApi()):
            return va.analyze_segment(object(), MEDIA, 1, 235, 475, "cctv.mp4", charged=llm_usage.TurnUsage(),
                                      uncharged=llm_usage.TurnUsage(), create=script, sleep=lambda s: None)

    def test_stops_reading_once_a_request_nears_the_long_context_line(self):
        script = Scripted(response([read_call(0, 2)], input_tokens=250_000), response(text="[00:00:00] ok"))
        self.run_segment(script)
        self.assertIn("Finish your answer now", script.requests[1]["input"][-1]["output"])

    def test_stops_reading_once_the_part_has_used_its_input(self):
        script = Scripted(response([read_call(0, 2)], input_tokens=150_000), response([read_call(2, 4, "c2")], input_tokens=150_000),
                          response(text="[00:00:00] ok"))
        with mock.patch.object(va, "VIDEO_READ_MAX_TOTAL_INPUT_TOKENS", 300_000):
            self.run_segment(script)
        self.assertNotIn("Finish your answer now", str(script.requests[1]["input"][-1]["output"]))
        self.assertIn("Finish your answer now", script.requests[2]["input"][-1]["output"])


class QuestionTimeTests(unittest.TestCase):
    def test_a_lawyers_time_is_given_in_the_clips_time_too(self):
        self.assertEqual(va.question_in_clip_time("what happens at 4:10?", 235, 475),
                         "what happens at 4:10 of the full video ([00:00:15] in this clip)?")
        self.assertIn("outside this clip", va.question_in_clip_time("and at 0:30?", 235, 475))

    def test_the_question_sent_to_the_model_carries_the_clip_time(self):
        script = Scripted(response(text="[00:00:15] The driver gets out."))
        with patched(FakeApi()):
            text = va.analyze_segment(object(), MEDIA, 1, 235, 475, "cctv.mp4", "what happens at 4:10?",
                                      charged=llm_usage.TurnUsage(), uncharged=llm_usage.TurnUsage(), create=script, sleep=lambda s: None)
        self.assertIn("[00:00:15] in this clip", script.requests[0]["input"][0]["content"][1]["text"])
        # The answer, in clip time, comes back in the full video's time.
        self.assertIn("[00:04:10] The driver gets out.", text)


class DeadlineTests(unittest.TestCase):
    def test_no_request_is_made_after_the_deadline(self):
        script = Scripted(response(text="[00:00:00] ok"))
        with patched(FakeApi()), self.assertRaises(va.RetryLater):
            va.analyze_segment(object(), MEDIA, 1, 235, 475, "cctv.mp4", "q", charged=llm_usage.TurnUsage(),
                               uncharged=llm_usage.TurnUsage(), create=lambda client, **kw: va.create_response(client, **kw),
                               sleep=lambda s: None, max_attempts=1, deadline=time.monotonic() - 1)
        self.assertEqual(script.requests, [])

    def test_a_request_gets_only_the_time_left(self):
        seen = {}

        class Client:
            class responses:
                class with_raw_response:
                    @staticmethod
                    def create(**kw):
                        seen.update(kw)
                        raise va.RetryLater("stop here")

        token = va._DEADLINE.set(time.monotonic() + 30)
        try:
            with self.assertRaises(va.RetryLater):
                va.create_response(Client(), model="m")
        finally:
            va._DEADLINE.reset(token)
        self.assertTrue(0 < seen["timeout"] <= 30)


class SecondLookTests(unittest.TestCase):
    def setUp(self):
        self.timelines = [{"index": 1, "start_sec": 235, "end_sec": 475, "timeline": "[00:04:10] The driver gets out."}]

    def run_final(self, script):
        with patched(FakeApi()):
            return va.final_analysis(object(), self.timelines, "", "", [MEDIA], "cctv.mp4", charged=llm_usage.TurnUsage(),
                                     uncharged=llm_usage.TurnUsage(), create=script, sleep=lambda s: None)

    def draft(self, moments):
        import json
        return response(text=json.dumps({"analysis": "## Summary\nA car.", "key_moments": moments}))

    def test_moments_that_arent_objects_are_skipped(self):
        script = Scripted(self.draft([250, "x", {"at_sec": 250, "what": "door"}]), response(text="[00:00:15] Door opens."),
                          response(text="final"))
        self.assertEqual(self.run_final(script), "final")
        self.assertEqual(len(script.requests), 3)

    def test_a_part_that_cant_be_looked_at_again_keeps_the_rest(self):
        script = Scripted(self.draft([{"at_sec": 250, "what": "door"}]), response(text="final"))
        with mock.patch.object(va, "_look", side_effect=va.PermanentFailure("No frames were found for this part")):
            self.assertEqual(self.run_final(script), "final")
        self.assertIn("the closer look did not finish", script.requests[1]["input"][0]["content"][0]["text"])


if __name__ == "__main__":
    unittest.main()
