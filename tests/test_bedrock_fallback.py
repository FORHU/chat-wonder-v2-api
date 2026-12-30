"""Amazon Bedrock fallback when OpenAI is out of credits (bedrock_fallback.py)."""
import os
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import httpx
import openai

import bedrock_fallback
import llm_usage
from legal_responses_chain import create_response

ENV = {"AWS_BEARER_TOKEN_BEDROCK": "test-bedrock-key"}
LUNA = "global.openai.gpt-5.6-luna"


def _error(cls, status, body):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls("error", response=httpx.Response(status, request=request), body=body)


def out_of_credits():
    return _error(openai.RateLimitError, 429, {
        "message": "You exceeded your current quota, please check your plan and billing details.",
        "type": "insufficient_quota", "code": "insufficient_quota"})


def no_credits_in_stream():
    """What the SDK raises when OpenAI accepts a streamed request and then sends the no-credits
    error as the stream's first event: a plain APIError, with no HTTP status."""
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    message = ("You have no credits remaining. Add credits to continue using the API at "
               "https://platform.openai.com/settings/organization/billing/.")
    return openai.APIError(message, request, body={"message": message, "type": "invalid_request_error"})


def failing_stream(events, error):
    """A stream that yields `events`, then raises `error` on the next read."""
    def gen():
        yield from events
        raise error
    return gen()


def rate_limited():
    return _error(openai.RateLimitError, 429, {
        "message": "Rate limit reached for requests", "type": "requests", "code": "rate_limit_exceeded"})


def bad_request():
    return _error(openai.BadRequestError, 400, {"message": "Unsupported parameter: 'reasoning_effort'"})


def access_denied():
    return _error(openai.PermissionDeniedError, 403, {"message": "You don't have access to the model"})


def cc_usage(p, c):
    return NS(prompt_tokens=p, completion_tokens=c, total_tokens=p + c,
              prompt_tokens_details=NS(cached_tokens=0))


class Endpoint:
    """Records every create() call; raises the queued errors first, then returns `result`."""

    def __init__(self, result=None, errors=()):
        self.calls = []
        self.errors = list(errors)
        self.result = result

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            raise self.errors.pop(0)
        result = self.result(kwargs) if callable(self.result) else self.result
        return iter(result) if kwargs.get("stream") else result


def openai_client(endpoint, base_url="https://api.openai.com/v1/"):
    return NS(chat=NS(completions=endpoint), responses=endpoint, base_url=base_url,
              with_options=lambda **kw: openai_client(endpoint, base_url))


def completion(model, text="ok"):
    return NS(model=model, usage=cc_usage(10, 5),
              choices=[NS(message=NS(content=text, tool_calls=None), finish_reason="stop")])


class Base(unittest.TestCase):
    def setUp(self):
        bedrock_fallback.reset()
        self.addCleanup(bedrock_fallback.reset)
        env = patch.dict(os.environ, ENV)
        env.start()
        self.addCleanup(env.stop)
        for name in ("BEDROCK_REGION", "BEDROCK_FALLBACK_MODEL", "BEDROCK_FALLBACK_MODEL_MAP",
                     "BEDROCK_FALLBACK_BASE_URL", "BEDROCK_FALLBACK_COOLDOWN_SECONDS",
                     "BEDROCK_FALLBACK_ENABLED", "BEDROCK_FALLBACK_FORCE"):
            os.environ.pop(name, None)
        self.bedrock = Endpoint(result=lambda kw: completion("global.openai.gpt-6.2-astra", "from bedrock"))
        patcher = patch.object(bedrock_fallback, "get_client", return_value=openai_client(
            self.bedrock, "https://bedrock-runtime.ap-southeast-1.amazonaws.com/openai/v1"))
        patcher.start()
        self.addCleanup(patcher.stop)


class DetectionTests(unittest.TestCase):
    def test_out_of_credits_is_recognised(self):
        self.assertTrue(bedrock_fallback.is_out_of_credits(out_of_credits()))

    def test_no_credits_remaining_wording_is_recognised(self):
        self.assertTrue(bedrock_fallback.is_out_of_credits(no_credits_in_stream()))
        newer = _error(openai.RateLimitError, 429, {"message": "You have no credits remaining. Add credits."})
        self.assertTrue(bedrock_fallback.is_out_of_credits(newer))

    def test_a_connection_error_is_not(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        self.assertFalse(bedrock_fallback.is_out_of_credits(openai.APIConnectionError(request=request)))

    def test_ordinary_rate_limit_is_not(self):
        self.assertFalse(bedrock_fallback.is_out_of_credits(rate_limited()))

    def test_other_errors_are_not(self):
        self.assertFalse(bedrock_fallback.is_out_of_credits(bad_request()))
        self.assertFalse(bedrock_fallback.is_out_of_credits(RuntimeError("insufficient_quota")))

    def test_deepseek_and_bedrock_clients_are_not_openai(self):
        self.assertTrue(bedrock_fallback.is_openai_client(NS(base_url="https://api.openai.com/v1/")))
        self.assertFalse(bedrock_fallback.is_openai_client(NS(base_url="https://api.deepseek.com")))
        self.assertFalse(bedrock_fallback.is_openai_client(
            NS(base_url="https://bedrock-runtime.ap-southeast-1.amazonaws.com/openai/v1")))

    def test_defaults_and_overrides(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(bedrock_fallback.enabled())
            self.assertEqual(bedrock_fallback.base_url(),
                             "https://bedrock-runtime.ap-southeast-1.amazonaws.com/openai/v1")
            self.assertEqual(bedrock_fallback.bedrock_model("some-new-model"), "global.openai.gpt-6.2-astra")
        with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "k", "BEDROCK_REGION": "us-west-2",
                                     "BEDROCK_FALLBACK_MODEL": "global.openai.gpt-6.2-sol",
                                     "BEDROCK_FALLBACK_MODEL_MAP": '{"GPT-6.1-terra": "global.openai.gpt-6.3-astra"}'}):
            self.assertTrue(bedrock_fallback.enabled())
            self.assertIn("bedrock-runtime.us-west-2.amazonaws.com", bedrock_fallback.base_url())
            self.assertEqual(bedrock_fallback.bedrock_model("gpt-6.1-terra"), "global.openai.gpt-6.3-astra")
            self.assertEqual(bedrock_fallback.bedrock_model("gpt-5.6-luna"), LUNA)
            self.assertEqual(bedrock_fallback.bedrock_model("some-new-model"), "global.openai.gpt-6.2-sol")
        with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "k", "BEDROCK_FALLBACK_ENABLED": "false"}):
            self.assertFalse(bedrock_fallback.enabled())


class ModelMatchTests(unittest.TestCase):
    # Every chat model id found in chat-wonder-v2-api and ilovelawyer-api on 2026-12-23.
    TWINS = ("gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol", "gpt-6-luna", "gpt-6-sol", "gpt-6-astra",
             "gpt-6.1-terra", "gpt-6.1-sol")

    def setUp(self):
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_each_gpt_5_6_and_6_model_falls_back_to_the_same_model_on_bedrock(self):
        for model in self.TWINS:
            self.assertEqual(bedrock_fallback.bedrock_model(model), f"global.openai.{model}")

    def test_older_models_go_to_the_nearest_tier(self):
        for model in ("gpt-4o-mini", "gpt-4.1-mini", "gpt-3.5-turbo"):
            self.assertEqual(bedrock_fallback.bedrock_model(model), LUNA)
        for model in ("gpt-4o", "gpt-4.1", "gpt-4"):
            self.assertEqual(bedrock_fallback.bedrock_model(model), "global.openai.gpt-5.6-terra")

    def test_a_dated_snapshot_matches_its_model(self):
        self.assertEqual(bedrock_fallback.bedrock_model("gpt-5.6-luna-2026-09-01"), LUNA)
        self.assertEqual(bedrock_fallback.bedrock_model("GPT-6-Sol"), "global.openai.gpt-6-sol")


class ChatCompletionsTests(Base):
    def test_out_of_credits_retries_the_call_on_bedrock_and_records_usage_there(self):
        turn = llm_usage.start_turn()
        openai_endpoint = Endpoint(errors=[out_of_credits()])
        client = llm_usage.UsageTrackingOpenAI(openai_client(openai_endpoint))
        result = client.chat.completions.create(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}],
            temperature=0.2, logprobs=True, store=True, response_format={"type": "json_object"})
        self.assertEqual(result.choices[0].message.content, "from bedrock")
        sent = self.bedrock.calls[0]
        self.assertEqual(sent["model"], LUNA)
        self.assertEqual(sent["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        for dropped in ("temperature", "logprobs", "store"):
            self.assertNotIn(dropped, sent)
        usage = turn.to_dict()
        self.assertEqual((usage["model"], usage["total_tokens"]), ("bedrock/" + LUNA, 15))

    def test_later_calls_skip_openai_during_the_cooldown(self):
        openai_endpoint = Endpoint(errors=[out_of_credits()], result=completion("gpt-4o-mini"))
        client = llm_usage.UsageTrackingOpenAI(openai_client(openai_endpoint))
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
        self.assertEqual((len(openai_endpoint.calls), len(self.bedrock.calls)), (1, 2))

    def test_no_cooldown_when_set_to_zero(self):
        os.environ["BEDROCK_FALLBACK_COOLDOWN_SECONDS"] = "0"
        openai_endpoint = Endpoint(errors=[out_of_credits()], result=completion("gpt-4o-mini"))
        client = llm_usage.UsageTrackingOpenAI(openai_client(openai_endpoint))
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
        result = client.chat.completions.create(model="gpt-4o-mini", messages=[])
        self.assertEqual(result.model, "gpt-4o-mini")
        self.assertEqual((len(openai_endpoint.calls), len(self.bedrock.calls)), (2, 1))

    def test_force_switch_sends_calls_straight_to_bedrock(self):
        os.environ["BEDROCK_FALLBACK_FORCE"] = "true"
        openai_endpoint = Endpoint(result=completion("gpt-4o-mini"))
        client = llm_usage.UsageTrackingOpenAI(openai_client(openai_endpoint))
        result = client.chat.completions.create(model="gpt-4o-mini", messages=[])
        self.assertEqual(result.model, "bedrock/" + LUNA)
        self.assertEqual(openai_endpoint.calls, [])

    def test_force_switch_does_nothing_without_a_key(self):
        os.environ["BEDROCK_FALLBACK_FORCE"] = "true"
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK")
        openai_endpoint = Endpoint(result=completion("gpt-4o-mini"))
        client = llm_usage.UsageTrackingOpenAI(openai_client(openai_endpoint))
        client.chat.completions.create(model="gpt-4o-mini", messages=[])
        self.assertEqual(len(openai_endpoint.calls), 1)
        self.assertEqual(self.bedrock.calls, [])

    def test_ordinary_rate_limit_is_not_redirected(self):
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[rate_limited()])))
        with self.assertRaises(openai.RateLimitError):
            client.chat.completions.create(model="gpt-4o-mini", messages=[])
        self.assertEqual(self.bedrock.calls, [])

    def test_without_a_bedrock_key_the_error_is_raised_as_today(self):
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK")
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        with self.assertRaises(openai.RateLimitError):
            client.chat.completions.create(model="gpt-4o-mini", messages=[])
        self.assertEqual(self.bedrock.calls, [])

    def test_deepseek_client_is_never_redirected(self):
        endpoint = Endpoint(errors=[out_of_credits()])
        client = llm_usage.UsageTrackingOpenAI(openai_client(endpoint, "https://api.deepseek.com"))
        with self.assertRaises(openai.RateLimitError):
            client.chat.completions.create(model="deepseek-chat", messages=[])
        self.assertEqual(self.bedrock.calls, [])

    def test_streamed_tool_call_comes_back_in_the_same_shape(self):
        turn = llm_usage.start_turn()
        chunks = [
            NS(model="global.openai.gpt-6.2-astra", usage=None, choices=[NS(delta=NS(
                content=None, tool_calls=[NS(index=0, id="call_1", function=NS(name="get_case", arguments='{"id"'))]))]),
            NS(model="global.openai.gpt-6.2-astra", usage=None, choices=[NS(delta=NS(
                content=None, tool_calls=[NS(index=0, id=None, function=NS(name=None, arguments=': 7}'))]))]),
            NS(model="global.openai.gpt-6.2-astra", usage=cc_usage(30, 4), choices=[]),
        ]
        self.bedrock.result = chunks
        tools = [{"type": "function", "function": {"name": "get_case", "parameters": {"type": "object"}}}]
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        out = list(client.chat.completions.create(model="gpt-6.1-sol", messages=[], tools=tools,
                                                  tool_choice="auto", parallel_tool_calls=False, stream=True))
        self.assertEqual(len(out), 2)  # the usage-only chunk is recorded, not passed on
        args = "".join(c.choices[0].delta.tool_calls[0].function.arguments for c in out)
        self.assertEqual(args, '{"id": 7}')
        sent = self.bedrock.calls[0]
        self.assertEqual(sent["stream_options"], {"include_usage": True})
        self.assertEqual(sent["tools"], tools)
        self.assertEqual(sent["model"], "global.openai.gpt-6.1-sol")
        self.assertEqual(turn.to_dict()["model"], "bedrock/global.openai.gpt-6.1-sol")

    def test_a_rejected_optional_field_is_retried_without_it(self):
        self.bedrock.errors = [bad_request()]
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        result = client.chat.completions.create(model="gpt-5.6-terra", messages=[], reasoning_effort="none",
                                                parallel_tool_calls=False)
        self.assertEqual(result.choices[0].message.content, "from bedrock")
        # reasoning_effort is kept on the retry: some models 400 on tools without it.
        self.assertEqual(self.bedrock.calls[1]["reasoning_effort"], "none")
        self.assertIn("parallel_tool_calls", self.bedrock.calls[0])
        self.assertNotIn("parallel_tool_calls", self.bedrock.calls[1])

    def test_a_refused_twin_is_retried_on_the_default_model(self):
        turn = llm_usage.start_turn()
        self.bedrock.errors = [access_denied()]
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        client.chat.completions.create(model="gpt-6-sol", messages=[])
        self.assertEqual([c["model"] for c in self.bedrock.calls],
                         ["global.openai.gpt-6-sol", "global.openai.gpt-6.2-astra"])
        self.assertEqual(turn.to_dict()["model"], "bedrock/global.openai.gpt-6.2-astra")

    def test_the_last_refusal_is_raised(self):
        self.bedrock.errors = [access_denied(), access_denied(), access_denied()]
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        with self.assertRaises(openai.PermissionDeniedError):
            client.chat.completions.create(model="gpt-6-sol", messages=[], reasoning_effort="low",
                                           parallel_tool_calls=False)
        self.assertEqual(len(self.bedrock.calls), 3)

    def test_an_older_model_is_shaped_for_its_bedrock_stand_in(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        client.chat.completions.create(model="gpt-4o-mini", messages=[], max_tokens=40, temperature=0.2,
                                       tools=tools)
        sent = self.bedrock.calls[0]
        self.assertEqual(len(self.bedrock.calls), 1)
        self.assertEqual(sent["model"], LUNA)
        self.assertEqual(sent["max_completion_tokens"], 40)
        self.assertNotIn("max_tokens", sent)
        self.assertNotIn("temperature", sent)
        self.assertEqual(sent["reasoning_effort"], "none")
        self.assertEqual(sent["tools"], tools)

    def test_an_older_model_without_tools_does_no_reasoning(self):
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        client.chat.completions.create(model="gpt-4o", messages=[], max_tokens=40)
        sent = self.bedrock.calls[0]
        self.assertEqual(sent["model"], "global.openai.gpt-5.6-terra")
        self.assertEqual(sent["reasoning_effort"], "none")

    def test_a_twin_keeps_its_own_reasoning_effort(self):
        client = llm_usage.UsageTrackingOpenAI(openai_client(Endpoint(errors=[out_of_credits()])))
        client.chat.completions.create(model="gpt-6-sol", messages=[], reasoning_effort="high")
        self.assertEqual(self.bedrock.calls[0]["reasoning_effort"], "high")


class ResponsesApiTests(Base):
    def test_streamed_response_falls_back_with_store_off_and_usage_recorded(self):
        turn = llm_usage.start_turn()
        events = [
            NS(type="response.output_text.delta", delta="Answer"),
            NS(type="response.completed", response=NS(
                model="global.openai.gpt-6.2-astra",
                usage=NS(input_tokens=40, output_tokens=8, input_tokens_details=NS(cached_tokens=0)))),
        ]
        self.bedrock.result = events
        client = openai_client(Endpoint(errors=[out_of_credits()]))
        out = list(create_response(client, model="gpt-5.6-terra", input=[{"role": "user", "content": "q"}],
                                   stream=True, reasoning={"effort": "high"}, tools=[], tool_choice="auto"))
        self.assertEqual([e.type for e in out], ["response.output_text.delta", "response.completed"])
        sent = self.bedrock.calls[0]
        self.assertEqual(sent["model"], "global.openai.gpt-5.6-terra")
        self.assertIs(sent["store"], False)
        self.assertEqual(sent["reasoning"], {"effort": "high"})
        usage = turn.to_dict()
        self.assertEqual((usage["model"], usage["prompt_tokens"]), ("bedrock/global.openai.gpt-5.6-terra", 40))

    def test_non_streamed_response_uses_the_model_map(self):
        self.bedrock.result = lambda kw: NS(model=kw["model"], output_text="judge says ok",
                                            usage=NS(input_tokens=3, output_tokens=2))
        client = openai_client(Endpoint(errors=[out_of_credits()]))
        result = create_response(client, model="gpt-6.1-terra", input=[], reasoning={"effort": "low"}, timeout=90)
        self.assertEqual(result.output_text, "judge says ok")
        self.assertEqual(result.model, "bedrock/global.openai.gpt-6.1-terra")
        self.assertEqual(self.bedrock.calls[0]["timeout"], 90)

    def test_every_bedrock_attempt_keeps_store_off(self):
        self.bedrock.errors = [bad_request(), bad_request()]
        self.bedrock.result = lambda kw: NS(model=kw["model"], output_text="ok",
                                            usage=NS(input_tokens=1, output_tokens=1))
        client = openai_client(Endpoint(errors=[out_of_credits()]))
        create_response(client, model="gpt-6-sol", input=[], reasoning={"effort": "low"},
                        parallel_tool_calls=False)
        self.assertEqual(len(self.bedrock.calls), 3)
        for call in self.bedrock.calls:
            self.assertIs(call["store"], False)

    def test_openai_is_used_when_it_has_credits(self):
        openai_endpoint = Endpoint(result=NS(model="gpt-5.6-terra", output_text="openai",
                                             usage=NS(input_tokens=1, output_tokens=1)))
        result = create_response(openai_client(openai_endpoint), model="gpt-5.6-terra", input=[])
        self.assertEqual(result.output_text, "openai")
        self.assertIs(openai_endpoint.calls[0]["store"], False)
        self.assertEqual(self.bedrock.calls, [])


class StreamStartTests(Base):
    """OpenAI accepts the streamed request, then reports no credits as the stream's first event."""

    def bedrock_events(self):
        return [
            NS(type="response.output_text.delta", delta="From Bedrock"),
            NS(type="response.completed", response=NS(
                model="global.openai.gpt-5.6-terra",
                usage=NS(input_tokens=7, output_tokens=3, input_tokens_details=NS(cached_tokens=0)))),
        ]

    def responses_call(self, openai_stream):
        endpoint = Endpoint(result=lambda kw: openai_stream)
        client = openai_client(endpoint)
        out = list(create_response(client, model="gpt-5.6-terra", input=[{"role": "user", "content": "q"}],
                                   stream=True, tools=[], tool_choice="auto"))
        return endpoint, out

    def test_error_as_the_first_event_goes_to_bedrock(self):
        self.bedrock.result = self.bedrock_events()
        _, out = self.responses_call(failing_stream([], no_credits_in_stream()))
        self.assertEqual([e.type for e in out], ["response.output_text.delta", "response.completed"])
        self.assertEqual(out[0].delta, "From Bedrock")
        self.assertIs(self.bedrock.calls[0]["store"], False)

    def test_error_after_only_lead_events_goes_to_bedrock(self):
        self.bedrock.result = self.bedrock_events()
        lead = [NS(type="response.created"), NS(type="response.in_progress")]
        _, out = self.responses_call(failing_stream(lead, no_credits_in_stream()))
        self.assertEqual([e.type for e in out], ["response.output_text.delta", "response.completed"])

    def test_failed_event_for_no_credits_goes_to_bedrock(self):
        self.bedrock.result = self.bedrock_events()
        failed = NS(type="response.failed", response=NS(error=NS(
            code="insufficient_quota", message="You have no credits remaining.")))
        _, out = self.responses_call(iter([NS(type="response.created"), failed]))
        self.assertEqual(out[0].delta, "From Bedrock")

    def test_later_calls_skip_openai_during_the_cooldown(self):
        self.bedrock.result = self.bedrock_events()
        self.responses_call(failing_stream([], no_credits_in_stream()))
        endpoint, _ = self.responses_call(failing_stream([], no_credits_in_stream()))
        self.assertEqual(endpoint.calls, [])
        self.assertEqual(len(self.bedrock.calls), 2)

    def test_error_after_output_has_started_is_raised(self):
        started = [NS(type="response.created"), NS(type="response.output_text.delta", delta="Part")]
        with self.assertRaises(openai.APIError):
            self.responses_call(failing_stream(started, no_credits_in_stream()))
        self.assertEqual(self.bedrock.calls, [])

    def test_other_stream_errors_are_raised(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        other = openai.APIError("The server had an error", request, body={"message": "The server had an error"})
        with self.assertRaises(openai.APIError):
            self.responses_call(failing_stream([], other))
        self.assertEqual(self.bedrock.calls, [])

    def test_without_a_bedrock_key_the_error_is_raised_as_today(self):
        os.environ.pop("AWS_BEARER_TOKEN_BEDROCK", None)
        with self.assertRaises(openai.APIError):
            self.responses_call(failing_stream([], no_credits_in_stream()))
        self.assertEqual(self.bedrock.calls, [])

    def test_a_healthy_stream_is_passed_through_whole(self):
        events = [NS(type="response.created"), NS(type="response.output_text.delta", delta="A"),
                  NS(type="response.output_text.delta", delta="B")]
        endpoint, out = self.responses_call(iter(events))
        self.assertEqual([getattr(e, "delta", None) for e in out], [None, "A", "B"])
        self.assertEqual(self.bedrock.calls, [])

    def test_chat_completions_stream_error_goes_to_bedrock(self):
        chunk = NS(model="global.openai.gpt-5.6-luna", usage=None,
                   choices=[NS(delta=NS(content="From Bedrock", tool_calls=None), finish_reason=None)])
        self.bedrock.result = [chunk]
        endpoint = Endpoint(result=lambda kw: failing_stream([], no_credits_in_stream()))
        client = llm_usage.UsageTrackingOpenAI(openai_client(endpoint))
        out = list(client.chat.completions.create(model="gpt-4o-mini", messages=[], stream=True))
        self.assertEqual(out[0].choices[0].delta.content, "From Bedrock")


class TraceTranslationTests(Base):
    def test_trace_summaries_are_translated_on_bedrock_when_openai_is_out(self):
        import trace_locale
        self.bedrock.result = lambda kw: completion(kw["model"], '{"translations": ["가"]}')
        client = openai_client(Endpoint(errors=[out_of_credits()]))
        translate = trace_locale.make_openai_translator(lambda: "gpt-5.6-luna")
        self.assertEqual(translate(["Searching"], "Korean", client), ["가"])
        sent = self.bedrock.calls[0]
        self.assertEqual(sent["model"], LUNA)
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertNotIn("temperature", sent)

    def test_other_translation_errors_still_raise(self):
        import trace_locale
        client = openai_client(Endpoint(errors=[rate_limited()]))
        translate = trace_locale.make_openai_translator(lambda: "gpt-5.6-luna")
        with self.assertRaises(openai.RateLimitError):
            translate(["Searching"], "Korean", client)
        self.assertEqual(self.bedrock.calls, [])


class ClientTests(unittest.TestCase):
    def tearDown(self):
        bedrock_fallback.reset()

    def test_client_points_the_openai_sdk_at_bedrock_with_the_api_key(self):
        bedrock_fallback.reset()
        with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": "abc", "BEDROCK_REGION": ""}):
            client = bedrock_fallback.get_client()
            self.assertEqual(client.api_key, "abc")
            self.assertEqual(str(client.base_url),
                             "https://bedrock-runtime.ap-southeast-1.amazonaws.com/openai/v1/")
            self.assertIs(bedrock_fallback.get_client(), client)

    def test_client_sends_no_openai_organization_or_project_to_bedrock(self):
        bedrock_fallback.reset()
        env = {"AWS_BEARER_TOKEN_BEDROCK": "abc", "BEDROCK_REGION": "",
               "OPENAI_ORG_ID": "org-openai", "OPENAI_PROJECT_ID": "proj_openai"}
        with patch.dict(os.environ, env):
            headers = bedrock_fallback.get_client().default_headers
            self.assertNotIn("OpenAI-Organization", {k for k, v in headers.items() if isinstance(v, str)})
            self.assertNotIn("OpenAI-Project", {k for k, v in headers.items() if isinstance(v, str)})
            self.assertEqual(headers["Authorization"], "Bearer abc")

    def test_no_key_no_client(self):
        bedrock_fallback.reset()
        with patch.dict(os.environ, {"AWS_BEARER_TOKEN_BEDROCK": ""}):
            with self.assertRaises(bedrock_fallback.BedrockFallbackError):
                bedrock_fallback.get_client()


if __name__ == "__main__":
    unittest.main()
