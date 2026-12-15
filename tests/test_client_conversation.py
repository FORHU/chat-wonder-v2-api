import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import the_server as server


class ClientConversationTests(unittest.TestCase):
    def test_scoped_answer_uses_reviewed_facts_without_permission_to_propose_writes(self):
        payload = json.dumps({"task":"answer","latest":{"text":"Could you draft a subject line?"},"acceptedEdits":[]})
        persona, query, _, instructions = server.process_persona("[intake conversation] "+payload, "UK")
        messages = server.prepare_chat_messages(SimpleNamespace(prompt=["unrelated"]), query, instructions, persona)
        self.assertIn("acceptedEdits", messages[0]["content"])
        self.assertNotIn("relatedTurnIds", messages[0]["content"])
        self.assertEqual(messages[1]["content"], payload)

    def test_plain_turn_uses_just_the_scoped_case_context_and_regional_research(self):
        payload = '{"history":[],"latest":{"text":"hello"}}'
        for site, route in [("UK", "intake"), ("KR", "intake_kr"), ("PH", "intake_ph")]:
            with self.subTest(site=site):
                expected = server.CONVERSATION_RESEARCH_TOOLS[site]
                manifest = [{"function": {"name": n}} for n in expected | {"create_case", "find_lawyer"}]
                with patch.object(server._context, "all_fun_manifest", manifest):
                    persona, query, tools, instructions = server.process_persona("[intake conversation] "+payload, site)
                self.assertEqual({t["function"]["name"] for t in tools}, expected)
                state = SimpleNamespace(jurisdiction=site, prompt=["unrelated private session"])
                self.assertEqual(server._intake_route(persona, state), route)
                messages = server.prepare_chat_messages(state, query, instructions, persona)
                self.assertEqual(messages, [{"role":"system","content":instructions},{"role":"user","content":payload}])

    def test_citation_gate_cannot_modify_quoted_evidence_or_json_structure(self):
        proposal = {"reply":"Research in response", "draft":"Editable letter", "edits":[{"evidence":"Client's original words"}]}
        with patch.object(server, "_finalize_legal_citations", side_effect=lambda text, *a, **k: text + " checked") as gate:
            result = json.loads(server._finalize_conversation_json(json.dumps(proposal), []))
        self.assertEqual(gate.call_count, 2)
        self.assertEqual(result["reply"], "Research in response checked")
        self.assertEqual(result["edits"], proposal["edits"])

    def test_replies_and_drafts_can_quote_current_evidence(self):
        excerpt = "The east window was cracked before the keys were delivered."
        quoted = f'> "{excerpt}"'
        payload = json.dumps({"reply": quoted, "draft": quoted})
        for context in ({"evidence": excerpt}, {"latest": {"text": excerpt}},
                        {"history": [{"role": "user", "text": excerpt}]}):
            result = json.loads(server._finalize_conversation_json(payload, [], json.dumps(context)))
            self.assertEqual(result, {"reply": quoted, "draft": quoted})
        unrelated = {"history": [{"role": "assistant", "text": excerpt}]}
        result = json.loads(server._finalize_conversation_json(payload, [], json.dumps(unrelated)))
        self.assertNotIn(excerpt, result["reply"])
