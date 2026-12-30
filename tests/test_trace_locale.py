"""The AI Reasoning pane in the reader's language (trace_locale.py).

Every trace summary is written in English. For a session whose analysis_language (the reader's UI
language, sent by ilovelawyer-api) is Korean or Tagalog, the customer-facing summaries are
translated before they leave the server, in the order the steps happened, and never at the cost
of a step: a failed translation sends the English instead.
"""

import json
import threading
import time
import unittest
from types import SimpleNamespace

import trace_locale


def _state(analysis=None, reply=None):
    return SimpleNamespace(analysis_language=analysis, reply_language=reply)


class LanguageCodeTests(unittest.TestCase):
    def test_follows_the_analysis_language_first(self):
        self.assertEqual(trace_locale.language_code(_state("ko", "en")), "ko")
        self.assertEqual(trace_locale.language_code(_state("ko-KR")), "ko")
        self.assertEqual(trace_locale.language_code(_state("fil")), "tl")

    def test_an_english_ui_keeps_the_pane_in_english_even_for_a_korean_message(self):
        self.assertIsNone(trace_locale.language_code(_state("en", "ko")))

    def test_falls_back_to_the_reply_language(self):
        self.assertEqual(trace_locale.language_code(_state(None, "ko")), "ko")
        self.assertEqual(trace_locale.language_code(_state("xx", "tl")), "tl")

    def test_unknown_or_missing_leaves_english(self):
        self.assertIsNone(trace_locale.language_code(_state()))
        self.assertIsNone(trace_locale.language_code(_state("fr", "de")))
        self.assertIsNone(trace_locale.language_code(SimpleNamespace()))


class _Recorder:
    def __init__(self):
        self.out = []
        self.lock = threading.Lock()

    def __call__(self, payload):
        with self.lock:
            self.out.append(json.loads(payload))


def _fake_korean(calls):
    def translate(texts, language_name, client):
        calls.append((list(texts), language_name, client))
        return [f"[{language_name}] {t}" for t in texts]
    return translate


def _event(i, summary="The AI is now running 'search_korean_law' to retrieve the information it needs.", type_="action"):
    return {"type": type_, "text": f"dev {i}", "summary": summary, "session_id": "s1", "turn_id": "t1", "ts": float(i)}


class TraceLocalizerTests(unittest.TestCase):
    def test_translates_customer_summaries_and_keeps_the_english(self):
        calls, rec = [], _Recorder()
        loc = trace_locale.TraceLocalizer(_fake_korean(calls), rec)
        loc.submit("s1", _event(1, "The AI has finished reasoning."), "ko", "client-1")
        self.assertTrue(loc.flush("s1", 5))
        self.assertEqual(rec.out[0]["summary"], "[Korean] The AI has finished reasoning.")
        self.assertEqual(rec.out[0]["summary_en"], "The AI has finished reasoning.")
        self.assertEqual(rec.out[0]["summary_language"], "ko")
        self.assertEqual(rec.out[0]["text"], "dev 1")  # the developer text is never touched
        self.assertEqual(calls[0][2], "client-1")

    def test_keeps_the_order_of_the_steps(self):
        gate = threading.Event()

        def slow(texts, language_name, client):
            gate.wait(5)
            return [f"KO {t}" for t in texts]

        rec = _Recorder()
        loc = trace_locale.TraceLocalizer(slow, rec, max_batch=3)
        for i in range(10):
            loc.submit("s1", _event(i, f"step {i}"), "ko", None)
        gate.set()
        self.assertTrue(loc.flush("s1", 5))
        self.assertEqual([e["summary"] for e in rec.out], [f"KO step {i}" for i in range(10)])

    def test_events_without_a_customer_summary_still_pass_through_in_order(self):
        calls, rec = [], _Recorder()
        loc = trace_locale.TraceLocalizer(_fake_korean(calls), rec)
        loc.submit("s1", _event(1, "first"), "ko", None)
        loc.submit("s1", {"type": "metric", "text": "counter", "summary": None, "session_id": "s1", "ts": 2.0}, "ko", None)
        loc.submit("s1", _event(3, "third"), "ko", None)
        self.assertTrue(loc.flush("s1", 5))
        self.assertEqual([e["type"] for e in rec.out], ["action", "metric", "action"])
        self.assertIsNone(rec.out[1]["summary"])
        self.assertTrue(all("first" not in t for c in calls for t in c[0][1:]))  # nothing translated twice

    def test_a_repeated_line_is_translated_once(self):
        calls, rec = [], _Recorder()
        loc = trace_locale.TraceLocalizer(_fake_korean(calls), rec)
        for i in range(3):
            loc.submit("s1", _event(i, "The AI has finished reasoning."), "ko", None)
            self.assertTrue(loc.flush("s1", 5))
        self.assertEqual(sum(len(c[0]) for c in calls), 1)
        self.assertEqual({e["summary"] for e in rec.out}, {"[Korean] The AI has finished reasoning."})

    def test_a_failed_translation_sends_the_english_instead_of_dropping_the_step(self):
        def broken(texts, language_name, client):
            raise TimeoutError("model timed out")

        rec = _Recorder()
        loc = trace_locale.TraceLocalizer(broken, rec)
        loc.submit("s1", _event(1, "The AI checked its knowledge base."), "ko", None)
        self.assertTrue(loc.flush("s1", 5))
        self.assertEqual(rec.out[0]["summary"], "The AI checked its knowledge base.")
        self.assertEqual(rec.out[0]["summary_language"], "en")
        self.assertNotIn("summary_en", rec.out[0])

    def test_a_line_already_in_korean_is_not_sent_to_the_model(self):
        calls, rec = [], _Recorder()
        loc = trace_locale.TraceLocalizer(_fake_korean(calls), rec)
        loc.submit("s1", _event(1, "질문을 받았습니다: 임대차 보증금 반환"), "ko", None)
        self.assertTrue(loc.flush("s1", 5))
        self.assertEqual(calls, [])
        self.assertEqual(rec.out[0]["summary"], "질문을 받았습니다: 임대차 보증금 반환")

    def test_sessions_do_not_wait_on_each_other(self):
        gate = threading.Event()

        def translate(texts, language_name, client):
            if client == "slow":
                gate.wait(5)
            return [f"T {t}" for t in texts]

        rec = _Recorder()
        loc = trace_locale.TraceLocalizer(translate, rec)
        loc.submit("slow-session", _event(1, "a"), "ko", "slow")
        loc.submit("fast-session", _event(2, "b"), "tl", "fast")
        self.assertTrue(loc.flush("fast-session", 5))
        self.assertFalse(loc.flush("slow-session", 0.05))
        gate.set()
        self.assertTrue(loc.flush("slow-session", 5))
        self.assertEqual(len(rec.out), 2)

    def test_flush_of_an_idle_session_returns_at_once(self):
        loc = trace_locale.TraceLocalizer(_fake_korean([]), _Recorder())
        t0 = time.time()
        self.assertTrue(loc.flush("never-used", 5))
        self.assertLess(time.time() - t0, 0.5)

    def test_wrong_shaped_translation_is_rejected(self):
        class _Completions:
            def __init__(self, content):
                self.content = content

            def create(self, **_):
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])

        def client(content):
            return SimpleNamespace(chat=SimpleNamespace(completions=_Completions(content)))

        translate = trace_locale.make_openai_translator(lambda: "gpt-4o-mini")
        self.assertEqual(translate(["a", "b"], "Korean", client('{"translations": ["가", "나"]}')), ["가", "나"])
        with self.assertRaises(ValueError):
            translate(["a", "b"], "Korean", client('{"translations": ["가"]}'))
        with self.assertRaises(RuntimeError):
            translate(["a"], "Korean", None)


if __name__ == "__main__":
    unittest.main()
