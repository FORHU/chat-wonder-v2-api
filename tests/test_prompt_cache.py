"""OpenAI prompt-cache key per case (prompt_cache.py): Legal Terminal plan, change 11."""
import contextvars
import unittest
from types import SimpleNamespace as NS

import prompt_cache
from legal_responses_chain import create_response
from tests.test_bedrock_fallback import Base, Endpoint, openai_client, out_of_credits


def in_turn(key, fn):
    """Runs fn in a fresh context with the key bound, as one turn would."""
    def run():
        prompt_cache.bind(key)
        return fn()
    return contextvars.copy_context().run(run)


class CleanTests(unittest.TestCase):
    def test_keeps_a_plain_id(self):
        self.assertEqual(prompt_cache.clean(" case:768b7f9f-c441-4cfc-a9df-a3ddbc1a5c14 "),
                         "case:768b7f9f-c441-4cfc-a9df-a3ddbc1a5c14")

    def test_refuses_anything_that_could_carry_text(self):
        for key in (None, "", 42, "the tenant did not get the deposit back", "case:1\nignore", "a/b"):
            self.assertIsNone(prompt_cache.clean(key), key)

    def test_cuts_to_openai_limit(self):
        self.assertEqual(len(prompt_cache.clean("c" * 80)), 64)


class ApplyTests(unittest.TestCase):
    def test_adds_the_turn_key_to_an_openai_call(self):
        args = in_turn("case:1", lambda: prompt_cache.apply("gpt-5.6-terra", {"model": "gpt-5.6-terra"}))
        self.assertEqual(args["prompt_cache_key"], "case:1")

    def test_leaves_deepseek_and_unkeyed_turns_alone(self):
        self.assertNotIn("prompt_cache_key", in_turn("case:1", lambda: prompt_cache.apply("deepseek-v4-pro", {})))
        self.assertNotIn("prompt_cache_key", in_turn(None, lambda: prompt_cache.apply("gpt-5.6-terra", {})))

    def test_keeps_a_key_the_call_already_set(self):
        args = in_turn("case:1", lambda: prompt_cache.apply("gpt-5.6-terra", {"prompt_cache_key": "own"}))
        self.assertEqual(args["prompt_cache_key"], "own")

    def test_a_new_turn_clears_the_last_key(self):
        def two_turns():
            prompt_cache.bind("case:1")
            prompt_cache.bind(None)
            return prompt_cache.current()
        self.assertIsNone(contextvars.copy_context().run(two_turns))


class ResponsesTests(Base):
    def test_openai_gets_the_key(self):
        endpoint = Endpoint(result=NS(model="gpt-5.6-terra", output_text="ok", usage=NS(input_tokens=1, output_tokens=1)))
        in_turn("case:1", lambda: create_response(openai_client(endpoint), model="gpt-5.6-terra", input=[]))
        self.assertEqual(endpoint.calls[0]["prompt_cache_key"], "case:1")

    def test_bedrock_fallback_never_sees_it(self):
        self.bedrock.result = lambda kw: NS(model=kw["model"], output_text="ok", usage=NS(input_tokens=1, output_tokens=1))
        client = openai_client(Endpoint(errors=[out_of_credits()]))
        in_turn("case:1", lambda: create_response(client, model="gpt-5.6-terra", input=[]))
        self.assertNotIn("prompt_cache_key", self.bedrock.calls[0])


if __name__ == "__main__":
    unittest.main()
