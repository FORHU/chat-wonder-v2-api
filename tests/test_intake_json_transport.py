"""Check the SDK request, including tool continuations, through both intake transports."""

import asyncio
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import legal_responses_chain as responses
import the_server as srv


MODEL = "gpt-5.6-terra"
TOOL = {"type": "function", "function": {"name": "case_law_search", "description": "Search cases"}}
QUOTE = "REASON: paid ~500 for [F1]."
OBJECT = {"reply": "Received.", "edits": [{"evidence": QUOTE}], "suggestions": []}
CHAINS = (
    (srv.run_function_chain, False, False),
    (srv.streaming_run_function_chain, False, True),
    (responses.run_function_chain_responses, True, False),
    (responses.streaming_run_function_chain_responses, True, True),
)


def text_events(is_responses, output):
    if is_responses:
        return [NS(type="response.output_text.delta", delta=output)]
    return [NS(choices=[NS(delta=NS(content=output))])]


def tool_event(is_responses):
    call = NS(name="case_law_search", arguments="{}", type="function_call", call_id="call_1")
    if is_responses:
        return NS(type="response.output_item.done", output_index=0, item=call)
    return NS(choices=[NS(delta=NS(tool_calls=[NS(function=call)]))])


async def collect(stream):
    text = ""
    async for chunk in stream:
        if chunk == srv.DRAFT_DISCARD:
            text = ""
        elif not chunk.startswith("[TRACE]"):
            text += chunk
    return text


class IntakeJsonTransportTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.state = srv.ChatState()
        self.state.openai_client = self.client
        self.enterContext(patch.object(srv, "broadcast_trace"))
        self.enterContext(patch.object(srv, "execute_function_call", return_value={"results": []}))
        self.enterContext(patch.object(srv.routing_overrides, "get_override", return_value={}))

    def run_chain(self, chain, streaming, persona, tools, **extra):
        messages = [{"role": "system", "content": "Return JSON."}]
        result = chain(self.state, messages, persona=persona, tools=tools, model=MODEL,
                       auto_approval=True, **extra)
        return asyncio.run(collect(result)) if streaming else result

    def assert_format(self, args, is_responses):
        if is_responses:
            self.assertEqual(args.get("text"), {"format": {"type": "json_object"}})
            self.assertIs(args["store"], False)
            self.assertNotIn("response_format", args)
        else:
            self.assertEqual(args.get("response_format"), {"type": "json_object"})
            self.assertNotIn("text", args)

    def test_only_scoped_personas_request_json_and_preserve_pin_tools_and_optional_fields(self):
        for chain, is_responses, streaming in CHAINS:
            create = self.client.responses.create if is_responses else self.client.chat.completions.create
            for persona in ("client_conversation", "intake_file", "auto", "intake_kr"):
                with self.subTest(chain=chain.__name__, persona=persona):
                    scoped = persona in ("client_conversation", "intake_file")
                    tools = [] if persona == "intake_file" else [TOOL]
                    # File verifier tasks have their own fields and may omit suggestions entirely.
                    value = {"supported": [QUOTE]} if persona == "intake_file" else OBJECT
                    output = json.dumps(value) if scoped else "Normal reply"
                    create.return_value = text_events(is_responses, output)
                    received = self.run_chain(chain, streaming, persona, tools)
                    args = create.call_args.kwargs
                    self.assertEqual(args["model"], MODEL)
                    if tools:
                        names = [tool["name"] if is_responses else tool["function"]["name"] for tool in args["tools"]]
                        self.assertEqual(names, ["case_law_search"])
                        self.assertEqual(args["tool_choice"], "auto")
                    else:
                        self.assertNotIn("tools", args)
                    if scoped:
                        self.assert_format(args, is_responses)
                        self.assertEqual(json.loads(received), value)
                    else:
                        self.assertNotIn("text", args)
                        self.assertNotIn("response_format", args)
                        self.assertEqual(received, output)

    def test_tool_budget_final_call_produces_one_tool_free_json_object(self):
        for chain, is_responses, streaming in CHAINS:
            with self.subTest(chain=chain.__name__):
                create = self.client.responses.create if is_responses else self.client.chat.completions.create
                first = text_events(is_responses, '{"reply":"Before research"}') + [tool_event(is_responses)]
                final = json.dumps(OBJECT)
                result = NS(output_text=final, choices=[NS(message=NS(content=final))])
                create.reset_mock()
                create.side_effect = [first, result]
                received = self.run_chain(chain, streaming, "client_conversation", [TOOL], max_chains=1)
                self.assertEqual(json.loads(received), OBJECT)
                self.assertEqual(create.call_count, 2)
                args = create.call_args.kwargs
                self.assert_format(args, is_responses)
                self.assertNotIn("tools", args)
                self.assertEqual(args["model"], MODEL)
                self.assertIn("JSON", (args.get("input") or args["messages"])[-1]["content"])

    def test_ph_deepseek_tool_pin_uses_chat_object_format_after_responses_research(self):
        with (patch.object(srv.model_registry, "model_permitted", return_value=True),
              patch.object(srv.model_registry, "_deepseek_client", self.client),
              patch.object(srv.model_router, "decide_tool_model",
                           return_value={"model": "deepseek-chat", "decision_source": "manual"})):
            for chain, _, streaming in CHAINS[2:]:
                with self.subTest(chain=chain.__name__):
                    self.client.responses.create.return_value = [tool_event(True)]
                    self.client.chat.completions.create.return_value = text_events(False, json.dumps(OBJECT))
                    result = self.run_chain(chain, streaming, "client_conversation", [TOOL])
                    args = self.client.chat.completions.create.call_args.kwargs
                    self.assertEqual(args["model"], "deepseek-chat")
                    self.assertEqual(args["tools"], [TOOL])
                    self.assertEqual(args["extra_body"]["thinking"], {"type": "disabled"})
                    self.assert_format(args, False)
                    self.assertEqual(json.loads(result), OBJECT)

    def test_each_scoped_task_instructs_the_provider_to_generate_json(self):
        for tag, query in (("[intake conversation]", '{"task":"answer"}'),
                           ("[intake conversation]", "{}"), ("[intake file]", "Check my claim.")):
            with self.subTest(tag=tag, query=query):
                persona, query, _, instructions = srv.process_persona(f"{tag} {query}", "UK")
                messages = srv.prepare_chat_messages(self.state, query, instructions, persona)
                self.assertIn("JSON", messages[0]["content"])

    def test_rest_and_websocket_deliver_only_final_json_and_preserve_file_references(self):
        state = self.state
        state.case_document_manifest = [{"id": "fixture-doc", "name": 'A "quoted" file.pdf'}]
        state.doc_handle_by_id = {"fixture-doc": "F1"}
        api = TestClient(srv.app)
        with (patch.dict(srv._context.sessions, {"format-session": state}),
              patch.object(srv, "init_openai_client"),
              patch.object(srv, "_intake_model_override", return_value=(MODEL, "low")),
              patch.object(srv, "_legal_use_responses_api", return_value=True)):
            for tag in ("[intake conversation]", "[intake file]"):
                with self.subTest(tag=tag):
                    payload = {"session_id": "format-session", "jurisdiction": "UK", "user_input": tag + " {}"}
                    value = json.dumps(OBJECT)
                    self.client.responses.create.return_value = text_events(True, value)
                    response = api.post("/chat", json=payload)
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(json.loads(response.json()["response"]), OBJECT)
                    # Split a literal marker across provider chunks, including a frame-looking prefix.
                    quote = "REASON: paid ~500 for [F1]. [TRACE] label"
                    structured = dict(OBJECT, edits=[{"evidence": quote}])
                    raw = json.dumps(structured)
                    left, marker, right = raw.partition("[TRACE]")
                    self.client.responses.create.return_value = text_events(True, left) + text_events(True, marker + right)
                    with api.websocket_connect("/chat-stream") as ws:
                        ws.send_json(payload)
                        frames = []
                        while (frame := ws.receive_text()) != srv._context.__END__:
                            if not frame.startswith("[TRACE]"):
                                frames.append(json.loads(frame))
                    delivered, usage = frames
                    self.assertEqual(delivered, structured)
                    self.assertEqual(usage["type"], "usage")
                    self.assertEqual(json.loads(state.generated[-1]), structured)
