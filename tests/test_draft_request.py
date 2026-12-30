"""The lawyer app's "Draft a document" menu (PH lawyer features plan, task 11.2): a draft_request
makes the turn's first model call use the named drafting tool, so the menu always produces a
document; and draft_pleading adds a PH section outline for the pleadings the menu offers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import the_server

the_server._load_user_functions(overwrite_globals=True)
import resources.functions.user_functions as uf  # noqa: E402  (loaded above)


def _tool(name):
    return {"type": "function", "function": {"name": name, "description": "d", "parameters": {"type": "object", "properties": {}}}}


PH_MANIFEST = [_tool("generate_legal_document"), _tool("draft_pleading"), _tool("search_jurisprudence")]
UK_MANIFEST = [_tool("generate_legal_document_uk"), _tool("draft_pleading_uk"), _tool("get_legal_recommendation_uk")]
QUESTION = "Draft a demand letter for my client against the tenant who owes three months of rent."


class DraftForcedToolTests(unittest.TestCase):
    def test_forces_the_requested_ph_drafting_tool(self):
        state = SimpleNamespace(draft_request={"tool": "generate_legal_document", "document_type": "demand_letter", "fields": {}})
        self.assertEqual(the_server._uk_forced_first_tool("legal", state, QUESTION, PH_MANIFEST), "generate_legal_document")

    def test_is_used_once(self):
        state = SimpleNamespace(draft_request={"tool": "draft_pleading", "pleading_type": "complaint"})
        self.assertEqual(the_server._uk_forced_first_tool("legal", state, QUESTION, PH_MANIFEST), "draft_pleading")
        self.assertIsNone(the_server._uk_forced_first_tool("legal", state, QUESTION, PH_MANIFEST))

    def test_ignores_a_tool_of_another_persona_or_not_offered(self):
        state = SimpleNamespace(draft_request={"tool": "draft_pleading_uk"})
        self.assertIsNone(the_server._uk_forced_first_tool("legal", state, QUESTION, PH_MANIFEST))
        state = SimpleNamespace(draft_request={"tool": "search_jurisprudence"})
        self.assertIsNone(the_server._uk_forced_first_tool("legal", state, QUESTION, PH_MANIFEST))
        state = SimpleNamespace(draft_request={"tool": "draft_pleading"})
        self.assertIsNone(the_server._uk_forced_first_tool("legal", state, QUESTION, [_tool("search_jurisprudence")]))

    def test_uk_drafting_tool_wins_over_uk_research(self):
        state = SimpleNamespace(draft_request={"tool": "draft_pleading_uk"})
        self.assertEqual(the_server._uk_forced_first_tool("legal_uk", state, QUESTION, UK_MANIFEST), "draft_pleading_uk")

    def test_no_request_leaves_the_old_rule(self):
        state = SimpleNamespace(draft_request=None)
        self.assertIsNone(the_server._uk_forced_first_tool("legal", state, QUESTION, PH_MANIFEST))
        self.assertIsNone(the_server._uk_forced_first_tool("legal", SimpleNamespace(), QUESTION, PH_MANIFEST))

    def test_chat_request_accepts_draft_request(self):
        req = the_server.ChatRequest(user_input="[legal ai] draft", draft_request={"tool": "draft_pleading", "pleading_type": "answer"})
        self.assertEqual(req.draft_request["pleading_type"], "answer")
        self.assertIsNone(the_server.ChatRequest(user_input="x").draft_request)


class _FakeClient:
    def __init__(self):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="DRAFT"))])


def _prompt_for(pleading_type):
    fake = _FakeClient()
    with patch("openai.OpenAI", return_value=fake):
        uf.draft_pleading(pleading_type=pleading_type, case_facts="Facts.", grounds="Grounds.")
    return next(m["content"] for m in fake.calls[0]["messages"] if m["role"] == "user")


class PhPleadingOutlineTests(unittest.TestCase):
    def test_every_outline_reaches_the_prompt(self):
        for key, sections in uf.PH_PLEADING_OUTLINES.items():
            prompt = _prompt_for(key)
            self.assertIn("Follow this section outline", prompt, key)
            self.assertIn(sections[0], prompt, key)

    def test_matches_spaced_and_hyphenated_names(self):
        self.assertIn("Affirmative defenses", _prompt_for("Answer"))
        self.assertIn("Jurat", _prompt_for("Complaint-Affidavit"))
        self.assertIn("Timeliness", _prompt_for("Motion for Reconsideration"))

    def test_unknown_type_gets_no_outline(self):
        self.assertNotIn("Follow this section outline", _prompt_for("Opposition to Motion for Reconsideration"))


if __name__ == "__main__":
    unittest.main()
