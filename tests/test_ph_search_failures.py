"""A PH search that fails must not read as "no results" (PH dev, Dec 30: every legislation and
jurisprudence search in a chat showed 0 sources). _juris_call is mocked."""

import unittest
from unittest.mock import patch

import resources.functions.user_functions as uf


class PhSearchFailureTests(unittest.TestCase):
    def setUp(self):
        uf._search_cache.clear()

    def test_reply_without_results_list_is_a_failure(self):
        with patch.object(uf, "_juris_call", return_value={"text": "Found 3 cases ...", "raw_result": {}}):
            jur = uf.search_jurisprudence(query="security deposit")
            ra = uf.search_republic_acts(query="data privacy")
        self.assertFalse(jur["success"])
        self.assertIn("without a results list", jur["error"])
        self.assertFalse(ra["success"])

    def test_unreachable_juris_is_a_failure(self):
        with patch.object(uf, "_juris_call", side_effect=RuntimeError("403 Forbidden")):
            res = uf.search_jurisprudence(query="security deposit")
        self.assertFalse(res["success"])
        self.assertIn("403", res["error"])

    def test_empty_results_list_is_still_an_empty_search(self):
        with patch.object(uf, "_juris_call", return_value={"results": []}):
            res = uf.search_jurisprudence(query="security deposit")
        self.assertTrue(res["success"])
        self.assertEqual(res["total_results"], 0)


if __name__ == "__main__":
    unittest.main()
