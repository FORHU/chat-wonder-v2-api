"""get_legal_recommendation_kr: the KR sibling of get_legal_recommendation_uk.

Unlike the Philippine tool (which has GPT-4o write an answer from the titles it found), this returns a research pack of
candidate Korean statutes and decisions with no generated text about the law, because the KR persona may only state law
it has fetched. No live Korean Law MCP or OpenAI call: search_law and search_decisions are stubbed on the user_functions
module.
"""

import json
import unittest
from unittest.mock import patch

import the_server as srv

srv._load_user_functions(overwrite_globals=True)
import resources.functions.user_functions as uf  # noqa: E402  (loaded above)

TOOL = "get_legal_recommendation_kr"


def _statutes(n=1):
    return {
        "success": True,
        "results": [
            {"title": f"민법 {i}", "lawId": f"00{i}", "mst": f"M{i}", "url": f"https://law.go.kr/law/{i}",
             "content": "BODY TEXT THAT MUST NOT BE RETURNED", "score": 0.9}
            for i in range(n)
        ],
    }


def _decisions(n=1):
    return {
        "success": True,
        "results": [
            {"caseNumber": f"2020다{i}", "court": "대법원", "date": "2020-01-01", "domain": "precedent",
             "title": f"대법원 2020다{i} 판결", "summary": "SUMMARY THAT MUST NOT BE RETURNED"}
            for i in range(n)
        ],
    }


class _Searches:
    """Stubs uf.search_law / uf.search_decisions and records how they were called."""

    def __init__(self, statutes, decisions):
        self.calls = {"statutes": [], "decisions": []}
        self._patches = [
            patch.object(uf, "search_law", lambda **kw: (self.calls["statutes"].append(kw), statutes)[1]),
            patch.object(uf, "search_decisions", lambda **kw: (self.calls["decisions"].append(kw), decisions)[1]),
        ]

    def __enter__(self):
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


class GetLegalRecommendationKrTests(unittest.TestCase):
    def test_returns_statutes_and_decisions_with_identifying_fields_only(self):
        with _Searches(_statutes(2), _decisions(2)):
            r = uf.get_legal_recommendation_kr(legal_issue="부당해고")
        self.assertTrue(r["success"])
        self.assertEqual(r["issue"], "부당해고")
        self.assertEqual([x["title"] for x in r["statutes"]], ["민법 0", "민법 1"])
        self.assertEqual(r["decisions"][0]["caseNumber"], "2020다0")
        self.assertIn("url", r["statutes"][0])
        blob = json.dumps(r, ensure_ascii=False)
        self.assertNotIn("MUST NOT BE RETURNED", blob)  # snippet/body text never leaves the tool

    def test_keeps_at_most_five_rows_per_source(self):
        with _Searches(_statutes(9), _decisions(9)):
            r = uf.get_legal_recommendation_kr(legal_issue="임대차")
        self.assertEqual((len(r["statutes"]), len(r["decisions"])), (5, 5))

    def test_searches_both_sources_with_the_issue_and_a_limit(self):
        with _Searches(_statutes(), _decisions()) as s:
            uf.get_legal_recommendation_kr(legal_issue="해고예고", user_context="3년 근속")
        self.assertEqual(s.calls["statutes"], [{"query": "해고예고", "display": 5}])
        self.assertEqual(s.calls["decisions"], [{"domain": "precedent", "query": "해고예고", "display": 5}])

    def test_never_calls_an_llm(self):
        with _Searches(_statutes(), _decisions()), patch("openai.OpenAI", side_effect=AssertionError("must not call OpenAI")):
            r = uf.get_legal_recommendation_kr(legal_issue="해고예고")
        self.assertTrue(r["success"])

    def test_missing_issue_is_an_error_and_does_not_search(self):
        with _Searches(_statutes(), _decisions()) as s:
            r = uf.get_legal_recommendation_kr(legal_issue="  ")
        self.assertFalse(r["success"])
        self.assertEqual(s.calls, {"statutes": [], "decisions": []})

    def test_one_failing_search_still_returns_the_other_and_reports_the_failure(self):
        with _Searches({"success": False, "error": "timeout"}, _decisions()):
            r = uf.get_legal_recommendation_kr(legal_issue="과실상계")
        self.assertTrue(r["success"])
        self.assertEqual(r["statutes"], [])
        self.assertEqual(len(r["decisions"]), 1)
        self.assertEqual(r["search_errors"], {"statutes": "timeout"})

    def test_both_failing_is_a_failure(self):
        with _Searches({"success": False, "error": "a"}, {"success": False, "error": "b"}):
            r = uf.get_legal_recommendation_kr(legal_issue="과실상계")
        self.assertFalse(r["success"])
        self.assertEqual(r["search_errors"], {"statutes": "a", "decisions": "b"})

    def test_tells_the_model_to_fetch_before_stating_law_and_carries_a_disclaimer(self):
        with _Searches(_statutes(), _decisions()):
            r = uf.get_legal_recommendation_kr(legal_issue="과실상계")
        self.assertIn("fetch it", r["how_to_use"])
        self.assertIn("legal_analysis", r["how_to_use"])
        self.assertIn("not legal advice", r["disclaimer"])


class KrRecommendationWiringTests(unittest.TestCase):
    @staticmethod
    def _tool_names(tag):
        _persona, _cleaned, tools, _addendum = srv.process_persona(tag)
        return {t["function"]["name"] for t in (tools or [])}

    def test_kr_persona_has_it_and_the_philippine_persona_does_not(self):
        self.assertIn(TOOL, self._tool_names("[legal ai kr] 제 권리가 뭔가요"))
        self.assertNotIn(TOOL, self._tool_names("[legal ai] what are my rights"))

    def test_the_philippine_tool_is_still_philippine_only(self):
        self.assertIn("get_legal_recommendation", self._tool_names("[legal ai] what are my rights"))
        self.assertNotIn("get_legal_recommendation", self._tool_names("[legal ai kr] 제 권리가 뭔가요"))

    def test_manifest_entry_requires_the_issue(self):
        tool = next(t["function"] for t in srv._context.all_fun_manifest if t["function"]["name"] == TOOL)
        self.assertEqual(tool["parameters"]["required"], ["legal_issue"])
        self.assertIn("NOT an answer", tool["description"])

    def test_kr_prompt_says_when_to_use_it_and_that_it_is_not_an_answer(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[legal ai kr] 제 권리가 뭔가요")
        self.assertIn(TOOL, addendum)
        self.assertIn("starting list, not an answer", addendum)


class TraceTextTests(unittest.TestCase):
    def test_summary_counts_the_sources(self):
        text = srv._summarize_tool_result(TOOL, {"issue": "해고예고", "statutes": [1, 2], "decisions": [1]})
        self.assertIn("2 statute", text)
        self.assertIn("1 decision", text)

    def test_describe_and_label_use_the_issue(self):
        self.assertIn("해고예고", srv._describe_tool_args(TOOL, json.dumps({"legal_issue": "해고예고"}, ensure_ascii=False)))
        self.assertIn("해고예고", srv._trace_label_for_call(TOOL, {"legal_issue": "해고예고"}))


if __name__ == "__main__":
    unittest.main()
