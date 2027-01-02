import logging
import unittest
from types import SimpleNamespace as NS

from tool_call_args import accumulate_tool_call_delta, clear_tool_call_state, parse_tool_arguments


def _tc(index, name=None, arguments=None):
    return NS(index=index, function=NS(name=name, arguments=arguments))


class AccumulateToolCallDeltaTests(unittest.TestCase):
    def test_one_call_streamed_in_pieces_is_rebuilt(self):
        call = {"name": None, "arguments": ""}
        accumulate_tool_call_delta(call, [_tc(0, name="search_jurisprudence", arguments="")])
        accumulate_tool_call_delta(call, [_tc(0, arguments='{"query": ')])
        accumulate_tool_call_delta(call, [_tc(0, arguments='"deposit"}')])
        clear_tool_call_state(call)
        self.assertEqual(call, {"name": "search_jurisprudence", "arguments": '{"query": "deposit"}'})

    def test_a_second_call_in_the_same_reply_is_not_mixed_into_the_first(self):
        call = {"name": None, "arguments": ""}
        with self.assertLogs("tool_call_args", level=logging.WARNING):
            accumulate_tool_call_delta(call, [_tc(0, name="search_jurisprudence", arguments='{"query": "deposit"}')])
            accumulate_tool_call_delta(call, [_tc(1, name="search_republic_acts", arguments='{"query": "sale"}')])
        clear_tool_call_state(call)
        self.assertEqual(call, {"name": "search_jurisprudence", "arguments": '{"query": "deposit"}'})

    def test_a_delta_without_an_index_counts_as_the_first_call(self):
        call = {"name": None, "arguments": ""}
        accumulate_tool_call_delta(call, [NS(function=NS(name="get_case", arguments='{"id": "1"}'))])
        self.assertEqual(call["arguments"], '{"id": "1"}')


class ParseToolArgumentsTests(unittest.TestCase):
    def test_json_object_is_returned(self):
        self.assertEqual(parse_tool_arguments("x", '{"query": "deposit"}'), {"query": "deposit"})

    def test_two_objects_run_together_give_the_first(self):
        with self.assertLogs("tool_call_args", level=logging.WARNING):
            args = parse_tool_arguments("search_jurisprudence", '{"query": "deposit"}{"query": "sale"}')
        self.assertEqual(args, {"query": "deposit"})

    def test_unreadable_arguments_are_logged_and_give_an_empty_dict(self):
        with self.assertLogs("tool_call_args", level=logging.WARNING) as logs:
            self.assertEqual(parse_tool_arguments("search_jurisprudence", '{"query": "dep'), {})
        self.assertIn("search_jurisprudence", logs.output[0])

    def test_empty_arguments_give_an_empty_dict(self):
        self.assertEqual(parse_tool_arguments("x", ""), {})
        self.assertEqual(parse_tool_arguments("x", None), {})

    def test_a_json_value_that_is_not_an_object_gives_an_empty_dict(self):
        with self.assertLogs("tool_call_args", level=logging.WARNING):
            self.assertEqual(parse_tool_arguments("x", '["deposit"]'), {})


if __name__ == "__main__":
    unittest.main()
