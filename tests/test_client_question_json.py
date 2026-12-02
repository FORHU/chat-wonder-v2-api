import hashlib
import hmac
import os
import time
import unittest
from unittest.mock import MagicMock, patch

from fastapi import HTTPException

import the_server as srv


class ClientQuestionJsonTests(unittest.TestCase):
    def setUp(self):
        self.prompt = 'Return JSON questions about a fictional rental deposit.'
        self.request = srv.ChatRequest(user_input=self.prompt, session_id="test",
                                       jurisdiction="KR", response_format="json_object")
        env = patch.dict(os.environ, {"CHAT_WONDER_API_KEY": "unit-test-only"})
        env.start()
        self.addCleanup(env.stop)
        self.addCleanup(srv.routing_overrides.bind_signed_tenant, None)
        self.client = MagicMock()
        for context in (patch.dict(srv._context.sessions, {"test": srv.ChatState()}),
                        patch.object(srv._context, "openai_api_key", "test-only"),
                        patch.object(srv, "make_openai_client", return_value=self.client)):
            context.start()
            self.addCleanup(context.stop)

    def signed(self, tenant, audience):
        stamp = f"routing-v2:{tenant}:{audience}:{int(time.time())}"
        signature = hmac.new(b"unit-test-only", stamp.encode(), hashlib.sha256).hexdigest()
        return f"{stamp}:{signature}"

    def test_kr_plan_uses_intake_policy_json_and_no_tools(self):
        create = self.client.chat.completions.create
        create.return_value.choices[0].message.content = '{"questions":[],"dropped":[]}'
        with patch.dict(os.environ, {"INTAKE_KR_ROUTING_MODE": "MANUAL",
                                     "INTAKE_KR_MANUAL_MODEL": "deepseek-chat"}):
            result = srv.chat(self.request, self.signed("KR", "clients"))
        self.assertEqual(result["response"], '{"questions":[],"dropped":[]}')
        self.assertIn("usage", result)
        args = create.call_args.kwargs
        self.assertEqual(args["model"], "gpt-5.6-luna")
        self.assertEqual(args["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", args)
        self.assertEqual(args["messages"][-1], {"role": "user", "content": self.prompt})

    def test_uk_and_ph_use_their_signed_client_intake_pin(self):
        for tenant in ("PH", "UK"):
            self.request.jurisdiction = tenant
            self.client.chat.completions.create.return_value.choices[0].message.content = '{"questions":[]}'
            with self.subTest(tenant=tenant), patch.dict(os.environ, {
                    "INTAKE_ROUTING_MODE": "MANUAL", "INTAKE_MANUAL_MODEL": "gpt-6-luna"}):
                srv.chat(self.request, self.signed(tenant, "clients"))
                self.assertEqual(self.client.chat.completions.create.call_args.kwargs["model"], "gpt-6-luna")

    def test_missing_mismatched_and_lawyer_routing_do_not_call_provider(self):
        for header in (None, self.signed("UK", "clients"), self.signed("KR", "lawyers")):
            with self.subTest(header=bool(header)), self.assertRaises(HTTPException) as error:
                srv.chat(self.request, header)
            self.assertEqual(error.exception.status_code, 403)
        self.client.chat.completions.create.assert_not_called()

    def test_unusable_provider_result_is_retryable(self):
        for result in ("", "not json", "[]"):
            self.client.chat.completions.create.return_value.choices[0].message.content = result
            with self.subTest(result=result), self.assertRaises(HTTPException) as error:
                srv.chat(self.request, self.signed("KR", "clients"))
            self.assertEqual(error.exception.status_code, 502)

    def test_plain_chat_uses_existing_handler(self):
        request = srv.ChatRequest(user_input="hello")
        with patch.object(srv, "_chat", return_value={"response": "hello"}) as regular:
            self.assertEqual(srv.chat(request, None), {"response": "hello"})
            regular.assert_called_once_with(request)
