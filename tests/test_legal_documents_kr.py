"""Tests for the South Korea document tool (generate_legal_document_kr),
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


SAMPLE_DETAILS = {
    "power_of_attorney": dict(principal_name="김철수", agent_name="이영희", authority_scope="부동산 매매 계약 체결 및 등기 이전"),
    "demand_notice": dict(sender_name="김철수", recipient_name="이영희", claim_summary="미지급 용역대금", demand="1,000,000원 지급"),
    "promissory_note": dict(creditor_name="김철수", debtor_name="이영희", principal_amount="5,000,000원", repayment_terms="매월 500,000원씩 10회 분할 상환"),
    "lease_contract": dict(landlord_name="김철수", tenant_name="이영희", property_address="서울특별시 강남구 테헤란로 123", lease_term="2년", rent_amount="월 1,000,000원", property_type="residential"),
    "declaration_of_facts": dict(declarant_name="김철수", facts_declared="2026년 3월 5일 사고 현장에 있었다는 사실을 확인함"),
    "employment_termination_notice": dict(company_name="주식회사 Acme", employee_name="김철수", job_title="영업사원", termination_reason="경영상 필요에 의한 인원 감축", termination_date="2026년 12월 31일"),
}


class GenerateLegalDocumentKrTests(unittest.TestCase):
    def test_every_template_has_sample_details_and_formats_cleanly(self):
        # Guards against a template referencing a {placeholder} that is neither a required nor an
        # optional field (KeyError at draft time) — and against a template with no sample here.
        self.assertEqual(set(SAMPLE_DETAILS), set(uf.KR_DOCUMENT_TEMPLATES))
        for doc_type, details in SAMPLE_DETAILS.items():
            with self.subTest(doc_type=doc_type):
                fake = _FakeClient()
                with patch("openai.OpenAI", return_value=fake):
                    r = uf.generate_legal_document_kr(document_type=doc_type, **details)
                self.assertTrue(r["success"], r)
                self.assertEqual(r["content"], "DRAFTED KR TEXT")
                self.assertEqual(r["format"], "docx")
                self.assertIn("South Korea", fake.calls[0]["messages"][0]["content"])
                self.assertIn(list(details.values())[0], _user_prompt(fake))
                self.assertTrue(r["next_steps"])

    def test_missing_required_fields_returns_error_without_calling_openai(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            r = uf.generate_legal_document_kr(document_type="promissory_note", creditor_name="김철수")
        self.assertFalse(r["success"])
        self.assertEqual(set(r["missing_fields"]), {"debtor_name", "principal_amount", "repayment_terms"})
        self.assertEqual(fake.calls, [])

    def test_unknown_type_lists_available_types(self):
        r = uf.generate_legal_document_kr(document_type="affidavit_of_loss")  # Philippine-only type
        self.assertFalse(r["success"])
        self.assertEqual(set(r["available_types"]), set(uf.KR_DOCUMENT_TEMPLATES))

    def test_optional_fields_default_to_blanks(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.generate_legal_document_kr(document_type="lease_contract", **SAMPLE_DETAILS["lease_contract"])
        self.assertIn("보증금): [___]", _user_prompt(fake))

    def test_promissory_note_prompt_warns_against_inventing_an_interest_cap(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.generate_legal_document_kr(document_type="promissory_note", **SAMPLE_DETAILS["promissory_note"])
        prompt = _user_prompt(fake)
        self.assertIn("NEVER state a specific statutory cap rate from memory", prompt)
        self.assertIn("이자제한법", prompt)

    def test_employment_termination_prompt_cites_the_written_notice_requirement(self):
        fake = _FakeClient()
        with patch("openai.OpenAI", return_value=fake):
            uf.generate_legal_document_kr(document_type="employment_termination_notice", **SAMPLE_DETAILS["employment_termination_notice"])
        self.assertIn("근로기준법 제27조", _user_prompt(fake))

    def test_pdf_format_is_passed_through(self):
        with patch("openai.OpenAI", return_value=_FakeClient()):
            r = uf.generate_legal_document_kr(document_type="power_of_attorney", format="pdf", **SAMPLE_DETAILS["power_of_attorney"])
        self.assertEqual(r["format"], "pdf")


class KrManifestMatchesTemplatesTests(unittest.TestCase):
    """The model only sees the manifest. Every template field must be a declared parameter, labelled
    required/optional to match the template — otherwise the model asks for optional details or never
    supplies a field the template needs (the gap PH's own manifest has — see cw plan notes)."""

    def test_every_template_field_is_a_correctly_labelled_manifest_parameter(self):
        tool = next(
            t["function"] for t in srv._context.all_fun_manifest if t["function"]["name"] == "generate_legal_document_kr"
        )
        props = tool["parameters"]["properties"]
        self.assertEqual(set(tool["parameters"]["properties"]["document_type"]["enum"]), set(uf.KR_DOCUMENT_TEMPLATES))
        for doc_type, template in uf.KR_DOCUMENT_TEMPLATES.items():
            for field in template["required_fields"]:
                self.assertIn(field, props, f"{doc_type}.{field}")
                self.assertIn("(required)", props[field]["description"], f"{doc_type}.{field}")
            for field in template.get("optional_fields", []):
                self.assertIn(field, props, f"{doc_type}.{field}")
                self.assertNotIn("(required)", props[field]["description"], f"{doc_type}.{field}")
                self.assertIn("(optional)", props[field]["description"], f"{doc_type}.{field}")


class KrPersonaWiringTests(unittest.TestCase):
    @staticmethod
    def _tool_names(tag: str) -> set:
        _persona, _cleaned, tools, _addendum = srv.process_persona(tag)
        return {t["function"]["name"] for t in (tools or [])}

    def test_kr_persona_has_the_kr_document_tools_and_not_the_philippine_ones(self):
        names = self._tool_names("[legal ai kr] draft a power of attorney")
        self.assertIn("generate_legal_document_kr", names)
        self.assertFalse({"generate_legal_document", "draft_pleading"} & names)

    def test_philippine_persona_does_not_get_the_kr_document_tools(self):
        names = self._tool_names("[legal ai] draft an affidavit")
        self.assertIn("generate_legal_document", names)
        self.assertNotIn("generate_legal_document_kr", names)

    def test_kr_prompt_names_the_document_drafting_tools(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[legal ai kr] draft a 위임장")
        self.assertIn("generate_legal_document_kr", addendum)
        self.assertIn("draft_pleading_kr", addendum)


class DocumentHandoffTests(unittest.TestCase):
    """The drafted text goes to ilovelawyer-api via the session state, not via the model — the
    model only gets a note, otherwise it pastes the whole document into the chat reply."""

    def _run(self, tool_name: str, persona_result: dict):
        sid = "test-doc-handoff-kr"
        srv._context.sessions[sid] = srv.ChatState()
        try:
            with patch.dict(srv.__dict__, {tool_name: lambda **kw: dict(persona_result)}):
                model_facing = srv.execute_function_call({"name": tool_name, "arguments": json.dumps({})}, session_id=sid)
            return model_facing, srv._context.sessions[sid].last_generated_file_result
        finally:
            srv._context.sessions.pop(sid, None)

    def test_kr_document_is_captured_and_hidden_from_the_model(self):
        result = {"success": True, "content": "FULL KR DOCUMENT", "format": "pdf", "document_type": "power_of_attorney", "document_name": "위임장 (Power of Attorney)"}
        model_facing, captured = self._run("generate_legal_document_kr", result)
        self.assertEqual(captured, {"content": "FULL KR DOCUMENT", "format": "pdf", "document_type": "power_of_attorney", "document_name": "위임장 (Power of Attorney)"})
        self.assertNotIn("content", model_facing)
        self.assertNotIn("FULL KR DOCUMENT", json.dumps(model_facing, ensure_ascii=False))
        self.assertIn("#download", model_facing["document_delivery"])

    def test_failed_draft_is_not_captured_and_is_returned_unchanged(self):
        result = {"success": False, "error": "Missing required fields"}
        model_facing, captured = self._run("generate_legal_document_kr", result)
        self.assertEqual(captured, {})
        self.assertEqual(model_facing, result)


if __name__ == "__main__":
    unittest.main()
