"""Chat-Completions-vs-/v1/responses endpoint choice in reason_loop/streaming_reason_loop and
the two HITL-resume paths is decided by persona name, not by what the resolved model can
actually survive. gpt-6-astra/gpt-6.1-sol 400 on every Chat Completions call that carries
tools, under any reasoning_effort (model_registry.requires_responses_api) -- these tests prove
the generic model-driven branch added in the_server.py fires regardless of persona, without
touching the existing legal/intake persona-name routing. Wiring-only: no OpenAI call, no live
data.
"""

import asyncio
import unittest
from unittest.mock import patch

import model_router
import legal_responses_chain
import the_server as srv

srv._load_user_functions(overwrite_globals=True)


class ReasonLoopRoutesByModelRegardlessOfPersonaTests(unittest.TestCase):
    def test_auto_persona_with_astra_model_routes_through_responses(self):
        with patch.object(model_router, "permitted_default", return_value="gpt-6-astra"), \
             patch.object(legal_responses_chain, "run_function_chain_responses", return_value="ok") as responses_mock, \
             patch.object(srv, "run_function_chain", return_value="ok") as completions_mock:
            srv.reason_loop(srv.ChatState(), "hello", persona="auto")
        responses_mock.assert_called_once()
        completions_mock.assert_not_called()

    def test_auto_persona_with_default_model_still_uses_chat_completions(self):
        with patch.object(model_router, "permitted_default", return_value="gpt-5.6-luna"), \
             patch.object(legal_responses_chain, "run_function_chain_responses") as responses_mock, \
             patch.object(srv, "run_function_chain", return_value="ok") as completions_mock:
            srv.reason_loop(srv.ChatState(), "hello", persona="auto")
        completions_mock.assert_called_once()
        responses_mock.assert_not_called()

    def test_streaming_auto_persona_with_sol_model_routes_through_responses(self):
        async def _responses_stream(*args, **kwargs):
            yield "ok"

        async def run():
            with patch.object(model_router, "permitted_default", return_value="gpt-6.1-sol"), \
                 patch.object(legal_responses_chain, "streaming_run_function_chain_responses", side_effect=_responses_stream) as responses_mock, \
                 patch.object(srv, "streaming_run_function_chain") as completions_mock:
                async for _ in srv.streaming_reason_loop(srv.ChatState(), "hello", persona="auto"):
                    pass
            responses_mock.assert_called_once()
            completions_mock.assert_not_called()

        asyncio.run(run())

    def test_streaming_auto_persona_with_default_model_still_uses_chat_completions(self):
        async def _completions_stream(*args, **kwargs):
            yield "ok"

        async def run():
            with patch.object(model_router, "permitted_default", return_value="gpt-5.6-luna"), \
                 patch.object(legal_responses_chain, "streaming_run_function_chain_responses") as responses_mock, \
                 patch.object(srv, "streaming_run_function_chain", side_effect=_completions_stream) as completions_mock:
                async for _ in srv.streaming_reason_loop(srv.ChatState(), "hello", persona="auto"):
                    pass
            completions_mock.assert_called_once()
            responses_mock.assert_not_called()

        asyncio.run(run())


class HitlResumeRoutesByModelAndFixesIntakeDetectionTests(unittest.TestCase):
    def _register_session(self, addendum_override):
        session_id = "test-session-routing"
        state = srv.ChatState()
        state.prompt = ["hello"]
        state.pending_function_call = {"name": "noop", "arguments": "{}"}
        state.pending_messages = [{"role": "user", "content": "hello"}]
        state.pending_tools = None
        state.pending_addendum = addendum_override
        srv._context.sessions[session_id] = state
        self.addCleanup(srv._context.sessions.pop, session_id, None)
        return session_id

    def test_intake_addendum_resume_uses_the_intake_model_override_not_auto(self):
        session_id = self._register_session("CASE INTAKE MODE")
        with patch.object(srv, "execute_function_call", return_value={}), \
             patch.object(srv, "_intake_model_override", return_value=("gpt-5.6-luna", "none")) as intake_override, \
             patch.object(srv, "run_function_chain", return_value="ok"):
            srv.approve(srv.ApproveRequest(session_id=session_id, decision="skipped_continue"))
        intake_override.assert_called_once()
        self.assertEqual(intake_override.call_args[0][0], "intake")

    def test_astra_model_on_resume_routes_through_responses_regardless_of_persona(self):
        session_id = self._register_session(None)
        with patch.object(srv, "execute_function_call", return_value={}), \
             patch.object(srv, "_legal_model_override", return_value=("gpt-6-astra", "low", None, None)), \
             patch.object(legal_responses_chain, "run_function_chain_responses", return_value="ok") as responses_mock, \
             patch.object(srv, "run_function_chain") as completions_mock:
            srv.approve(srv.ApproveRequest(session_id=session_id, decision="skipped_continue"))
        responses_mock.assert_called_once()
        completions_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
