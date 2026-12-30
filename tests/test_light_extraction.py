"""Light extraction mode for JSON panes (light_extraction.py): Legal Terminal plan, change 9.
The real /chat handler, tracker and client proxy run; only the model is faked."""

import unittest
from types import SimpleNamespace as NS
from unittest import mock

import light_extraction
import llm_usage
import the_server as srv

REPLY = '[WITNESSES]\n[{"name": "Sam"}]\n[/WITNESSES]'


class LightExtractionTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def create(**kw):
            self.calls.append(kw)
            return NS(model=kw.get("model"), usage=NS(prompt_tokens=10, completion_tokens=5, total_tokens=15,
                                                      prompt_tokens_details=NS(cached_tokens=0)),
                      choices=[NS(message=NS(content=REPLY, tool_calls=None), finish_reason="stop")])

        factory = lambda **kw: llm_usage.UsageTrackingOpenAI(NS(chat=NS(completions=NS(create=create))))
        self.state = srv.ChatState()
        self.prefetch = mock.Mock(side_effect=lambda text: (text, []))
        for p in (
            mock.patch.object(srv, "make_openai_client", factory),
            mock.patch.object(srv._context, "openai_api_key", "k"),
            mock.patch.dict(srv._context.sessions, {"s1": self.state}),
            mock.patch.object(srv, "prepare_legal_turn", self.prefetch),
            mock.patch.object(srv, "_finalize_legal_response", lambda text, *a, **k: text),
            mock.patch.object(srv, "_generate_reasoning_explanation", lambda *a, **k: None),
            mock.patch.object(srv, "_generate_decision_records", lambda *a, **k: None),
        ):
            p.start()
            self.addCleanup(p.stop)

    def ask(self, **kw):
        return srv.chat(srv.ChatRequest(session_id="s1", user_input="[legal ai] Extract the witnesses as [WITNESSES].", **kw))

    def test_one_plain_call_with_a_short_prompt_and_no_tools(self):
        out = self.ask(light_extraction=True, reply_language="en", extras=[])
        self.assertEqual(out["response"], REPLY)
        self.assertEqual(len(self.calls), 1)
        call = self.calls[0]
        self.assertNotIn("tools", call)
        self.assertEqual(call["max_completion_tokens"], light_extraction.MAX_OUTPUT_TOKENS)
        system, user = call["messages"]
        self.assertTrue(system["content"].startswith(light_extraction.SYSTEM_PROMPT))
        self.assertIn("`en`-locale", system["content"])
        self.assertNotIn("verbose", system["content"] + user["content"])
        self.assertIn("Extract the witnesses", user["content"])
        self.prefetch.assert_not_called()

    def test_the_prompt_lets_the_model_copy_document_ids(self):
        # The scene, event, witness and damages panes check each sourceRef's docId against the
        # case's documents, so a prompt that forbids ids drops every source.
        prompt = light_extraction.SYSTEM_PROMPT
        self.assertNotIn("never by an internal id", prompt)
        self.assertIn("copy the id exactly", prompt)

    def test_a_turn_without_the_flag_keeps_the_full_agent(self):
        seen = {}

        def fake_reason_loop(state, user_input, **kw):
            seen.update(kw, light=state.light_extraction)
            return "the answer"

        with mock.patch.object(srv, "reason_loop", fake_reason_loop):
            self.assertEqual(self.ask()["response"], "the answer")
        self.assertFalse(seen["light"])
        self.assertNotEqual(seen["addendum_override"], light_extraction.SYSTEM_PROMPT)

    def test_only_legal_personas_take_it(self):
        self.assertTrue(light_extraction.applies(NS(light_extraction=True), "legal_uk"))
        self.assertFalse(light_extraction.applies(NS(light_extraction=True), "intake"))
        self.assertFalse(light_extraction.applies(NS(light_extraction=None), "legal"))

    def test_reasoning_effort_none_is_not_sent(self):
        self.assertNotIn("reasoning_effort", light_extraction.completion_args("m", [], "none"))
        self.assertEqual(light_extraction.completion_args("m", [], "low")["reasoning_effort"], "low")


if __name__ == "__main__":
    unittest.main()
