"""ChatRequest.extras: a caller that names its post-answer extras gets only those (Legal Terminal panes)."""
from types import SimpleNamespace

import the_server


def test_no_extras_field_keeps_every_extra():
    request = the_server.ChatRequest(user_input="q")
    for name in ("structured_data", "reasoning", "decisions"):
        assert the_server._wants_extra(request, name)


def test_named_extras_only():
    request = the_server.ChatRequest(user_input="q", extras=["reasoning"])
    assert the_server._wants_extra(request, "reasoning")
    assert not the_server._wants_extra(request, "structured_data")
    assert not the_server._wants_extra(request, "decisions")


def test_empty_list_skips_all():
    request = the_server.ChatRequest(user_input="q", extras=[])
    assert not the_server._wants_extra(request, "reasoning")


def test_request_without_attribute():
    assert the_server._wants_extra(SimpleNamespace(), "decisions")
