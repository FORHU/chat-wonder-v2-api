"""_generate_audio_overview_script retries once on malformed JSON from the model, instead of
failing the whole Audio Overview outright — see the_server.py's comment on why: the failure is
in the model's sampling (observed: a dropped ',' delimiter mid-array), not in the prompt or the
input data, so a second attempt routinely succeeds where the first didn't."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import the_server as srv


def _completion(content: str):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class AudioOverviewScriptRetryTests(unittest.TestCase):
    def setUp(self):
        self.state = srv.ChatState()
        self.completion = self.enterContext(patch.object(srv.tier_routing, "text_completion", autospec=True))

    def test_retries_once_on_malformed_json_and_succeeds(self):
        good = {"turns": [{"speaker": "HOST_A", "text": "Hello."}]}
        self.completion.side_effect = [
            _completion('{"turns": [{"speaker": "HOST_A", "text": "Hello."}'),  # truncated, invalid JSON
            _completion(json.dumps(good)),
        ]
        result = srv._generate_audio_overview_script("Synthetic analysis", self.state)
        self.assertEqual(result, good)
        self.assertEqual(self.completion.call_count, 2)

    def test_gives_up_after_two_malformed_attempts(self):
        self.completion.side_effect = [
            _completion('{"turns": ['),
            _completion('{"turns": ['),
        ]
        result = srv._generate_audio_overview_script("Synthetic analysis", self.state)
        self.assertIsNone(result)
        self.assertEqual(self.completion.call_count, 2)

    def test_succeeds_on_first_attempt_makes_only_one_call(self):
        good = {"turns": [{"speaker": "HOST_A", "text": "Hello."}]}
        self.completion.return_value = _completion(json.dumps(good))
        result = srv._generate_audio_overview_script("Synthetic analysis", self.state)
        self.assertEqual(result, good)
        self.assertEqual(self.completion.call_count, 1)


if __name__ == "__main__":
    unittest.main()
