import base64
import hashlib
import hmac
import json
import os
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient

import legal_responses_chain
import llm_usage
import model_registry
import model_router
import routing_overrides
import the_server
import tier_routing as tier


class TierTests(unittest.TestCase):
    def setUp(self):
        self.secret = os.urandom(32).hex()
        self.now = int(time.time())
        self.env = patch.dict(os.environ, {"CHAT_WONDER_API_KEY": self.secret, "ILOVELAWYER_API_BASE": "http://localhost"})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(tier.bind, None)
        self.addCleanup(routing_overrides.bind_signed_tenant, None)
        policy_fetch = patch("ai_model_policy._fetch", return_value={("PH", "lawyers"): model_registry.ai_model_policy.CATALOG})
        policy_fetch.start()
        self.addCleanup(policy_fetch.stop)
        policy_expiry = patch("ai_model_policy._expires", 0)
        policy_expiry.start()
        self.addCleanup(policy_expiry.stop)
        routing_overrides.bind_signed_tenant(self.site_header("PH"))
        self.operations = []

    def sign(self, payload):
        return hmac.digest(self.secret.encode(), payload.encode(), hashlib.sha256).hex()

    def site_header(self, site):
        body = f"routing-v2:{site}:lawyers:{self.now}"
        return f"{body}:{self.sign(body)}"

    def token(self, **extra):
        claim = {"tenant": "PH", "v": 1, "feature": "legal_chat", "planId": "pro",
                 "actionId": "turn-one", "model": "gpt-5.6-terra", "exp": self.now + 300, **extra}
        body = base64.urlsafe_b64encode(json.dumps(claim).encode()).decode().rstrip("=")
        return f"{body}.{self.sign(body)}"

    def callback(self, context, operation, body):
        self.operations.append((operation, body))
        return {"maxOutputTokens": 24} if operation == "authorize" else {"costMicros": 12}

    def test_signature_expiry_tenant_and_provider_policy(self):
        for claim in [self.token() + "0", self.token(exp=self.now), self.token(exp=self.now + 950),
                      self.token(v=True), self.token(tenant="UK"), self.token(model="unknown")]:
            with self.subTest(claim=claim[:16]), self.assertRaises(tier.TierRoutingError):
                tier.bind(claim)
        routing_overrides.bind_signed_tenant(self.site_header("KR"))
        with self.assertRaises(tier.TierRoutingError):
            tier.bind(self.token(tenant="KR", model="deepseek-chat"))
        tier.bind(self.token(tenant="KR"))
        with self.assertRaises(tier.TierRoutingError):
            tier.selected("intake_kr")

    def test_route_precedes_persona_and_tools_only_for_claimed_turn(self):
        tier.bind(self.token())
        tools = [{"type": "function", "function": {"name": "get_case"}}]
        tier.bind_legal_tools("legal", tools)
        tier.check_tool("get_case")
        with self.assertRaises(tier.TierRoutingError):
            tier.check_tool("unknown_tool")
        with patch.object(routing_overrides, "get_override", return_value={
            "routingMode": "MANUAL", "manualPinnedModel": "deepseek-chat", "toolOverrides": {"get_case": "deepseek-chat"}
        }):
            for active, expected in [(True, "gpt-5.6-terra"), (False, "deepseek-chat")]:
                if not active:
                    tier.bind(None)
                self.assertEqual(model_router.decide_turn_model(None, "legal", "default")["model"], expected)
                self.assertEqual(model_router.decide_tool_model(None, "legal", "get_case", "default")["model"], expected)

    def test_mismatched_persona_fails_open_instead_of_blocking_the_turn(self):
        # Regression: tier_routing.selected() raises TierRoutingError when the bound tier's
        # persona doesn't match the call's persona. model_router must fail open here (keep the
        # default model), per this module's documented "any error means keep the default model,
        # never block the turn" contract -- not let the exception propagate and 409 the turn.
        tier.bind(self.token())  # bound to "legal" (PH's _PERSONAS entry)
        with patch.object(routing_overrides, "get_override", return_value={
            "routingMode": "AUTO", "manualPinnedModel": None, "toolOverrides": None,
        }):
            # Must not raise tier.TierRoutingError despite the bound tier being for "legal", not
            # "intake" -- it should simply be ignored and fall through to the normal default.
            turn_result = model_router.decide_turn_model(None, "intake", "gpt-5.6-luna")
            self.assertEqual(turn_result["model"], "gpt-5.6-luna")
            self.assertNotEqual(turn_result["decision_source"], "tier")
            tool_result = model_router.decide_tool_model(None, "intake", "get_case", "gpt-5.6-luna")
            self.assertEqual(tool_result["model"], "gpt-5.6-luna")
            self.assertNotEqual(tool_result["decision_source"], "tier")

    def test_fail_closed_before_dispatch_and_dont_charge_missing_usage_as_zero(self):
        tier.bind(self.token())
        client = MagicMock()
        with patch.object(tier, "_callback", return_value={"maxOutputTokens": 99999}):
            with self.assertRaises(tier.TierRoutingError):
                legal_responses_chain.create_response(client, model="gpt-5.6-terra", input=[])
        with patch.object(tier, "_callback", side_effect=self.callback):
            for kwargs in [{"model": "else", "input": []}, {"model": "gpt-5.6-terra", "previous_response_id": "history"}]:
                with self.assertRaises(tier.TierRoutingError):
                    legal_responses_chain.create_response(client, **kwargs)
            client.with_options.assert_not_called()
            client.with_options.return_value.responses.create.return_value = NS(usage=None)
            legal_responses_chain.create_response(client, model="gpt-5.6-terra", input=[])
            self.assertEqual([op for op, _ in self.operations], ["authorize"])

    def test_actual_sdk_caps_and_usage_for_chat_and_responses(self):
        for responses, model in [(True, "gpt-5.6-terra"), (False, "deepseek-reasoner")]:
            with self.subTest(model=model), patch.object(tier, "_callback", side_effect=self.callback):
                tier.bind(self.token(model=model))
                raw = MagicMock()
                returned_model = model + "-2026-10-01"
                usage = NS(prompt_tokens=12, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=3))
                provider_reply = NS(model=returned_model, usage=usage)
                if responses:
                    create = raw.with_options.return_value.responses.create
                    create.return_value = [NS(type="response.completed", response=provider_reply)]
                    list(legal_responses_chain.create_response(raw, model=model, input=[], stream=True))
                    cap = "max_output_tokens"
                    self.assertFalse(create.call_args.kwargs["store"])
                else:
                    create = raw.with_options.return_value.chat.completions.create
                    create.return_value = [NS(model=returned_model, usage=usage, choices=[1])]
                    proxy = llm_usage.UsageTrackingOpenAI(raw)
                    with patch.object(model_registry, "get_client", return_value=proxy) as factory:
                        list(tier.text_completion(raw, model="aux", messages=[], stream=True))
                    factory.assert_called_once_with(model, raw, persona="legal")
                    cap = "max_tokens"
                raw.with_options.assert_called_once_with(max_retries=0)
                self.assertEqual(create.call_args.kwargs[cap], 24)
                self.assertEqual(create.call_args.kwargs["model"], model)
                authorize, settle = self.operations[-2:]
                self.assertEqual((authorize[0], settle[0]), ("authorize", "settle"))
                self.assertEqual(authorize[1]["callId"], settle[1]["callId"])
                self.assertEqual(settle[1]["providerModel"], returned_model)
                self.assertEqual(settle[1]["cachedInputTokens"], 3)
        self.assertNotEqual(self.operations[0][1]["callId"], self.operations[2][1]["callId"])

    def test_versioned_transport_and_ordinary_route(self):
        client = TestClient(the_server.app)
        headers = {"x-routing-tenant": self.site_header("PH"), "x-routing-tier": self.token()}
        with patch.object(the_server, "_chat", side_effect=lambda req: {"model": tier.selected("legal")}):
            self.assertEqual(client.post("/chat/tier", json={}).status_code, 422)
            self.assertEqual(client.post("/chat/tier", json={}, headers=headers).json(), {"model": "gpt-5.6-terra"})
            self.assertEqual(client.post("/chat", json={}, headers=headers).json(), {"model": None})
            with client.websocket_connect("/chat-stream", headers=headers) as ws:
                self.assertIn((b"x-tier-routing-version", b"1"), ws.extra_headers)
            with client.websocket_connect("/chat-stream") as ws:
                self.assertNotIn((b"x-tier-routing-version", b"1"), ws.extra_headers)

    def test_artifact_requests_use_the_final_models_chat_arguments(self):
        artifact = {"turns": [{"speaker": "HOST_A", "text": "Synthetic analysis"}]}
        requests = []

        def capture(request):
            self.assertEqual(request.url.path, "/v1/chat/completions")
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "synthetic",
                "model": requests[-1]["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps(artifact)}}],
            })

        with httpx.Client(transport=httpx.MockTransport(capture)) as transport:
            client = llm_usage.make_openai_client(
                api_key="synthetic", base_url="https://example.test/v1", http_client=transport,
            )
            state = the_server.ChatState()
            state.openai_client = client
            for tenant in ("KR", "UK", None):
                with self.subTest(tenant=tenant), patch.object(the_server._context, "model", "gpt-4o-mini"):
                    routing_overrides.bind_signed_tenant(self.site_header(tenant) if tenant else None)
                    requests.clear()
                    analysis = "Synthetic analysis with no private case data."
                    tools = [{"name": "search_law", "result": "Synthetic source"}]
                    self.assertEqual(the_server._generate_audio_overview_script(analysis, state), artifact)
                    the_server._generate_structured_data(analysis, state)
                    the_server._generate_reasoning_explanation("Synthetic question", analysis, [], tools, state)
                    the_server._generate_decision_records("Synthetic question", analysis, [], tools, state)
                    self.assertEqual(len(requests), 4)
                    if tenant:
                        self.assertEqual(requests[0]["max_completion_tokens"], 8000)
                        for body in requests:
                            self.assertEqual(body["model"], "gpt-5.6-luna")
                            self.assertNotIn("max_tokens", body)
                            self.assertNotIn("temperature", body)
                        for body in requests[1:]:
                            self.assertNotIn("max_completion_tokens", body)
                    else:
                        self.assertEqual(requests[0]["max_tokens"], 8000)
                        self.assertEqual([body["temperature"] for body in requests], [0.4, 0.1, 0.2, 0.2])
                        for body in requests:
                            self.assertEqual(body["model"], "gpt-4o-mini")
                            self.assertNotIn("max_completion_tokens", body)

            requests.clear()
            tier.text_completion(client, model="gpt-5.6-luna", messages=[], max_tokens=100,
                                 max_completion_tokens=50, temperature=0.4)
            self.assertEqual(requests[0]["max_completion_tokens"], 50)
            self.assertNotIn("max_tokens", requests[0])
            self.assertNotIn("temperature", requests[0])

            requests.clear()
            routing_overrides.bind_signed_tenant(self.site_header("KR"))
            tier.bind(self.token(tenant="KR"))
            with patch.object(tier, "_callback", side_effect=self.callback):
                the_server._generate_audio_overview_script("Synthetic analysis", state)
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0]["model"], "gpt-5.6-terra")
            self.assertEqual(requests[0]["max_completion_tokens"], 24)
            self.assertEqual(requests[0]["temperature"], 0.4)
            self.assertNotIn("max_tokens", requests[0])
            self.assertEqual(self.operations[0][1]["maxOutputTokens"], 4096)
