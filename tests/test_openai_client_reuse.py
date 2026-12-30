"""One OpenAI client per set of options (llm_usage.make_openai_client): Legal Terminal plan, change 18."""

import unittest
from unittest import mock

import llm_usage


class OpenAIClientReuseTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(llm_usage._CLIENTS.clear)
        llm_usage._CLIENTS.clear()

    def test_same_options_share_one_client(self):
        a = llm_usage.make_openai_client(api_key="k1")
        b = llm_usage.make_openai_client(api_key="k1")
        self.assertIs(a._client, b._client)
        self.assertIsNot(a, b)

    def test_other_options_get_their_own_client(self):
        a = llm_usage.make_openai_client(api_key="k1")
        b = llm_usage.make_openai_client(api_key="k2")
        c = llm_usage.make_openai_client(api_key="k1", base_url="https://example.invalid/v1")
        self.assertIsNot(a._client, b._client)
        self.assertIsNot(a._client, c._client)

    def test_the_cache_stays_small(self):
        for i in range(llm_usage._MAX_CLIENTS + 5):
            llm_usage.make_openai_client(api_key=f"k{i}")
        self.assertLessEqual(len(llm_usage._CLIENTS), llm_usage._MAX_CLIENTS)

    def test_unhashable_options_still_work(self):
        client = llm_usage.make_openai_client(api_key="k1", default_headers={"x": "1"})
        self.assertIsNotNone(client._client)


if __name__ == "__main__":
    unittest.main()
