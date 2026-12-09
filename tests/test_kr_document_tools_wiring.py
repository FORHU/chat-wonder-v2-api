"""Wiring smoke test for the four new KR document-production tools (get_legal_recommendation_kr,
analyze_document_kr, generate_legal_document_kr, draft_pleading_kr): the manifest, the
legal_kr_whitelist, _DOCUMENT_TOOLS, and dispatch all have to agree, or the model either never sees
a tool or can't call it. Also regression-proofs the "don't repeat PH's gap" requirement: every
KR_DOCUMENT_TEMPLATES field must be a declared manifest parameter.
"""

import inspect
import json
import unittest

import the_server as srv

srv._load_user_functions(overwrite_globals=True)
import resources.functions.user_functions as uf  # noqa: E402  (loaded above)

NEW_TOOLS = (
    "get_legal_recommendation_kr",
    "analyze_document_kr",
    "generate_legal_document_kr",
    "draft_pleading_kr",
)


class ManifestWiringTests(unittest.TestCase):
    def test_manifest_file_parses(self):
        with open("resources/functions/user_functions.manifest", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertIsInstance(manifest, list)

    def test_each_new_tool_appears_exactly_once_with_declared_parameters(self):
        with open("resources/functions/user_functions.manifest", encoding="utf-8") as f:
            manifest = json.load(f)
        for name in NEW_TOOLS:
            with self.subTest(tool=name):
                matches = [b for b in manifest if b["function"]["name"] == name]
                self.assertEqual(len(matches), 1, name)
                self.assertEqual(matches[0].get("persona"), "legal_kr")
                self.assertIsInstance(matches[0]["function"]["parameters"]["properties"], dict)

    def test_every_kr_document_template_field_is_a_manifest_property(self):
        with open("resources/functions/user_functions.manifest", encoding="utf-8") as f:
            manifest = json.load(f)
        tool = next(b["function"] for b in manifest if b["function"]["name"] == "generate_legal_document_kr")
        props = tool["parameters"]["properties"]
        for doc_type, template in uf.KR_DOCUMENT_TEMPLATES.items():
            for field in template["required_fields"] + template.get("optional_fields", []):
                self.assertIn(field, props, f"{doc_type}.{field} missing from manifest")


class ServerWiringTests(unittest.TestCase):
    def test_all_four_tools_are_in_the_kr_whitelist(self):
        source = inspect.getsource(srv)
        whitelist_block = source[source.index("legal_kr_whitelist = ["):source.index("]", source.index("legal_kr_whitelist = ["))]
        for name in NEW_TOOLS:
            self.assertIn(f'"{name}"', whitelist_block, name)

    def test_generate_and_draft_are_in_document_tools(self):
        self.assertIn("generate_legal_document_kr", srv._DOCUMENT_TOOLS)
        self.assertIn("draft_pleading_kr", srv._DOCUMENT_TOOLS)

    def test_recommendation_and_analyze_are_not_in_document_tools(self):
        # Only the two drafting tools produce a downloadable file; the two research tools return
        # data for the model to read and reason over, not drafted content.
        self.assertNotIn("get_legal_recommendation_kr", srv._DOCUMENT_TOOLS)
        self.assertNotIn("analyze_document_kr", srv._DOCUMENT_TOOLS)

    def test_dispatch_resolves_all_four_names(self):
        for name in NEW_TOOLS:
            self.assertTrue(callable(getattr(srv, name, None)), name)


class PromptWiringTests(unittest.TestCase):
    def test_prompt_names_all_four_tools(self):
        with open("resources/prompts/legal_prompt_kr.txt", encoding="utf-8") as f:
            text = f.read()
        self.assertIn("DOCUMENT DRAFTING (SOUTH KOREA)", text)
        for name in NEW_TOOLS:
            self.assertIn(name, text, name)


if __name__ == "__main__":
    unittest.main()
