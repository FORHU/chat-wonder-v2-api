"""Exercise the audio locale through /chat-stream with synthetic model output."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

import the_server as srv


SOURCE_QUOTE = "서면 통지 없이 계약을 해지했다."
ANALYSIS = f'The witness said, "{SOURCE_QUOTE}"'
AUDIO_FRAME = "[AUDIO_OVERVIEW_DATA]"


class AudioOverviewLanguageTests(unittest.TestCase):
    def setUp(self):
        state = srv.ChatState()
        self.enterContext(patch.dict(srv._context.sessions, {"audio-locale-test": state}))
        self.enterContext(patch.object(srv, "streaming_reason_loop", self.fake_stream))
        self.enterContext(patch.object(srv, "init_openai_client"))
        self.enterContext(patch.object(srv, "_finalize_legal_response", return_value=ANALYSIS))
        self.enterContext(patch.object(srv, "_generate_structured_data", return_value=None))
        self.enterContext(patch.object(srv, "_generate_reasoning_explanation", return_value=None))
        self.enterContext(patch.object(srv, "_generate_decision_records", return_value=None))
        self.completion = self.enterContext(patch.object(srv.tier_routing, "text_completion", autospec=True))
        self.reply_routes = []

    async def fake_stream(self, state, user_input, **kwargs):
        self.reply_routes.append((kwargs["persona"], state.reply_language))
        yield ANALYSIS

    def send_request(self, ws, **fields):
        ws.send_json({
            "type": "chat",
            "session_id": "audio-locale-test",
            "jurisdiction": "KR",
            "user_input": "[legal ai] Generate an Audio Overview for this case.",
            **fields,
        })

    def receive_turn(self, ws):
        frames = []
        while (frame := ws.receive_text()) != "[DONE]":
            frames.append(frame)
        return frames

    def test_case_locales_and_legacy_requests_keep_the_same_audio_frame(self):
        cases = [
            ({"audio_overview_language": "Korean", "reply_language": "en"},
             "Korean", f'증인은 "{SOURCE_QUOTE}"라고 말했습니다.'),
            ({"audio_overview_language": "English", "reply_language": "ko"},
             "English", f'The witness said, "{SOURCE_QUOTE}"'),
            ({"reply_language": "ko"}, None, ANALYSIS),
            ({"audio_overview_language": None}, None, ANALYSIS),
            ({}, None, ANALYSIS),
        ]
        with TestClient(srv.app).websocket_connect("/chat-stream") as ws:
            for fields, language, dialogue in cases:
                with self.subTest(fields=fields):
                    payload = {"turns": [{"speaker": "HOST_A", "text": dialogue}]}
                    self.completion.return_value = SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))]
                    )

                    self.send_request(ws, **fields)
                    frames = self.receive_turn(ws)

                    audio = [frame for frame in frames if frame.startswith(AUDIO_FRAME)]
                    self.assertEqual(len(audio), 1)
                    self.assertEqual(json.loads(audio[0][len(AUDIO_FRAME):]), payload)
                    self.assertGreater(frames.index(audio[0]), frames.index(srv._context.__END__))
                    self.completion.assert_called_once()
                    system, source = self.completion.call_args.kwargs["messages"]
                    self.assertIn(SOURCE_QUOTE, source["content"])
                    if language is None:
                        self.assertEqual(system["content"], "Return only valid JSON. No markdown, no explanation.")
                    else:
                        self.assertIn(f"Write the hosts' dialogue in {language}.", system["content"])
                        self.assertIn("copy the quoted wording verbatim in its original language", system["content"])
                    self.assertEqual(self.reply_routes[-1], ("legal_kr", fields.get("reply_language")))
                    self.completion.reset_mock()

    def test_invalid_locale_is_rejected_and_the_socket_accepts_an_ordinary_turn(self):
        with TestClient(srv.app).websocket_connect("/chat-stream") as ws:
            for invalid in ("ko", "english", "French", {"language": "Korean"}):
                with self.subTest(invalid=invalid):
                    self.send_request(ws, audio_overview_language=invalid)
                    self.assertEqual(ws.receive_text(), "[Error] audio_overview_language must be Korean or English.")
                    self.assertEqual(ws.receive_text(), srv._context.__END__)
            self.assertEqual(self.reply_routes, [])

            self.send_request(
                ws,
                user_input="[legal ai] Summarize the witness statement.",
                audio_overview_language="Korean",
                reply_language="en",
            )
            frames = self.receive_turn(ws)

        self.assertEqual(self.reply_routes, [("legal_kr", "en")])
        self.assertFalse(any(frame.startswith(AUDIO_FRAME) for frame in frames))
        self.completion.assert_not_called()


if __name__ == "__main__":
    unittest.main()
