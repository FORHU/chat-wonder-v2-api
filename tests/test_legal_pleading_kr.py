"""Tests for the South Korea pleading tool (draft_pleading_kr),
their persona wiring, and the hand-off of drafted text to ilovelawyer-api for rendering. No live
OpenAI call — the client is faked the same way the other tool tests fake it.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import the_server as srv

srv._load_user_functions(overwrite_globals=True)
import resources.functions.user_functions as uf  # noqa: E402  (loaded above)


class _FakeClient:
    def __init__(self, content: str = "DRAFTED KR TEXT"):
        self.content = content
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.content))])


def _user_prompt(fake: _FakeClient) -> str:
    return next(m["content"] for m in fake.calls[0]["messages"] if m["role"] == "user")


class DraftPleadingKrTests(unittest.TestCase):
    def test_missing_required_fields_returns_error_without_calling_openai(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            r = uf.draft_pleading_kr(pleading_type="", case_facts="", grounds="")
        self.assertFalse(r["success"])
        self.assertEqual(set(r["missing_fields"]), {"pleading_type", "case_facts", "grounds"})
        self.assertEqual(fake.calls, [])

    def test_facts_grounds_and_structure_reach_the_prompt(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            r = uf.draft_pleading_kr(
                pleading_type="소장",
                case_facts="UNIQUE_FACT_MARKER_998",
                grounds="UNIQUE_GROUNDS_MARKER_777",
                court="서울중앙지방법원",
                case_number="2026가단1234",
            )
        self.assertTrue(r["success"])
        self.assertEqual(r["content"], "DRAFTED KR TEXT")
        self.assertEqual(r["pleading_type"], "소장")
        prompt = _user_prompt(fake)
        for expected in ("UNIQUE_FACT_MARKER_998", "UNIQUE_GROUNDS_MARKER_777", "서울중앙지방법원", "2026가단1234", "청구취지", "입증방법", "갑 제1호증"):
            self.assertIn(expected, prompt)

    def test_prompt_refuses_family_administrative_and_ip_matters_instead_of_substituting(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.draft_pleading_kr(pleading_type="소장", case_facts="이혼 소송", grounds="재산분할")
        prompt = _user_prompt(fake)
        self.assertIn("가정법원", prompt)
        self.assertIn("행정법원", prompt)
        self.assertIn("특허법원", prompt)
        self.assertIn("do NOT draft it", prompt)

    def test_prompt_forbids_a_fabricated_statement_of_truth(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.draft_pleading_kr(pleading_type="답변서", case_facts="Facts.", grounds="Grounds.")
        self.assertIn('Do NOT add a sworn "statement of truth" clause', _user_prompt(fake))

    def test_blanks_use_kr_style_placeholder(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.draft_pleading_kr(pleading_type="준비서면", case_facts="Some facts.", grounds="Some grounds.")
        self.assertIn("Court: [___]", _user_prompt(fake))

    def test_authorities_lift_the_citation_ban(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.draft_pleading_kr(
                pleading_type="소장",
                case_facts="부당해고.",
                grounds="정당한 이유 없는 해고.",
                authorities=[
                    {"citation": "대법원 2023다12345 판결", "proposition": "부당해고의 정당한 이유 판단기준"},
                ],
            )
        prompt = _user_prompt(fake)
        self.assertIn("대법원 2023다12345 판결", prompt)
        self.assertIn("부당해고의 정당한 이유 판단기준", prompt)
        self.assertNotIn("Cite only the procedural statute (e.g. 민사소송법)", prompt)
        self.assertIn("Do not cite any case law or statute that is not listed under Authorities", prompt)

    def test_no_authorities_keeps_the_existing_procedural_only_ban(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.draft_pleading_kr(pleading_type="답변서", case_facts="Facts.", grounds="Grounds.")
        prompt = _user_prompt(fake)
        self.assertIn("Cite only the procedural statute (e.g. 민사소송법) if directly on point", prompt)

    def test_manifest_declares_authorities_field_on_draft_pleading_kr(self):
        tool = next(x["function"] for x in srv._context.all_fun_manifest if x["function"]["name"] == "draft_pleading_kr")
        self.assertIn("authorities", tool["parameters"]["properties"])
        self.assertNotIn("authorities", tool["parameters"]["required"])


class KrPleadingWiringTests(unittest.TestCase):
    @staticmethod
    def _tool_names(tag: str) -> set:
        _persona, _cleaned, tools, _addendum = srv.process_persona(tag)
        return {t["function"]["name"] for t in (tools or [])}

    def test_kr_persona_has_draft_pleading_kr_and_not_the_philippine_pleading_tool(self):
        names = self._tool_names("[legal ai kr] 소장 작성해줘")
        self.assertIn("draft_pleading_kr", names)
        self.assertNotIn("draft_pleading", names)

    def test_philippine_persona_does_not_get_draft_pleading_kr(self):
        self.assertNotIn("draft_pleading_kr", self._tool_names("[legal ai] draft a motion"))

    def test_kr_prompt_offers_pleading_drafting(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[legal ai kr] 소장 작성해줘")
        self.assertIn("draft_pleading_kr", addendum)

    def test_manifest_declares_draft_pleading_kr_with_its_required_fields(self):
        tool = next(x["function"] for x in srv._context.all_fun_manifest if x["function"]["name"] == "draft_pleading_kr")
        self.assertEqual(set(tool["parameters"]["required"]), {"pleading_type", "case_facts", "grounds"})
        self.assertEqual(tool["parameters"]["properties"]["format"]["enum"], ["docx", "pdf"])


class KrPleadingHandoffTests(unittest.TestCase):
    """The drafted text goes to ilovelawyer-api through the session state, not through the model."""

    def _run(self, tool_name: str, persona_result: dict):
        sid = "test-doc-handoff-kr-pleading"
        srv._context.sessions[sid] = srv.ChatState()
        try:
            with patch.dict(srv.__dict__, {tool_name: lambda **kw: dict(persona_result)}):
                model_facing = srv.execute_function_call({"name": tool_name, "arguments": json.dumps({})}, session_id=sid)
            return model_facing, srv._context.sessions[sid].last_generated_file_result
        finally:
            srv._context.sessions.pop(sid, None)

    def test_kr_pleading_is_captured_using_its_pleading_type_as_the_name(self):
        result = {"success": True, "content": "FULL PLEADING", "format": "docx", "pleading_type": "소장"}
        model_facing, captured = self._run("draft_pleading_kr", result)
        self.assertEqual(captured["document_name"], "소장")
        self.assertEqual(captured["document_type"], "pleading")
        self.assertNotIn("content", model_facing)


if __name__ == "__main__":
    unittest.main()
