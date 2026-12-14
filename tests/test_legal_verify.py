"""Unit tests for the legal verify→refine loop.

Pure audit/feedback helpers are tested directly. The chain-level tests drive the
real tool-calling loops (Chat Completions + Responses API, sync + streaming)
against a fake OpenAI client whose first answer carries a phantom citation and
whose second answer is clean — asserting the model is shown the rejected draft
plus a [VERIFIER] message, and that the revised text is what ships.

No live OpenAI/juris.ph calls.
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import the_server as srv
import legal_responses_chain
from legal_verify import (
    DEFAULT_MIN_CONTRADICTION_RESOLUTIONS,
    DRAFT_DISCARD,
    audit_legal_draft,
    build_verifier_feedback,
    collect_tool_result_citables,
    count_contradiction_resolutions,
    extract_named_authorities,
    make_legal_verifier,
    missing_named_authorities,
)

POOL = [
    {"id": "abc", "title": "Manalo v. Republic", "url": "https://juris.ph/case/abc", "snippet": "the twin requirements of due process are notice and hearing"},
    {"id": "ra1", "title": "RA 11232", "url": "https://juris.ph/republic-act/ra1"},
]

GOOD = "See [Manalo Jurisprudence](https://juris.ph/case/abc)."
BAD = "See [Manalo Jurisprudence](https://juris.ph/case/zzz-made-up)."
TRUNCATED = "See [Manalo Jurisprudence](https://juris.ph/case/...)."
BAD_QUOTE = "> the Court held that mandamus lies against a purely ministerial refusal to act on the application\n\nParaphrase."


class AuditTests(unittest.TestCase):
    def test_clean_draft_has_no_issues(self):
        r = audit_legal_draft(GOOD, POOL)
        self.assertFalse(r.has_issues)

    def test_phantom_href_flagged(self):
        r = audit_legal_draft(BAD, POOL)
        self.assertEqual(r.unverified_urls, [("Manalo Jurisprudence", "https://juris.ph/case/zzz-made-up")])
        self.assertEqual(r.truncated_urls, [])

    def test_truncated_href_flagged_separately(self):
        r = audit_legal_draft(TRUNCATED, POOL)
        self.assertEqual(len(r.truncated_urls), 1)
        self.assertEqual(r.unverified_urls, [])

    def test_unverified_blockquote_flagged(self):
        r = audit_legal_draft(BAD_QUOTE, POOL)
        self.assertEqual(len(r.unverified_quotes), 1)

    def test_grounded_blockquote_not_flagged(self):
        r = audit_legal_draft("> the twin requirements of due process are notice and hearing", POOL)
        self.assertEqual(r.unverified_quotes, [])

    def test_short_or_linked_blockquotes_exempt(self):
        r = audit_legal_draft("> short quote\n> see [Manalo](https://juris.ph/case/abc) for the rule", POOL)
        self.assertEqual(r.unverified_quotes, [])

    def test_audit_matches_what_finalizer_would_gate(self):
        """The audit must flag exactly the links the post-hoc gate would demote."""
        from legal_citations import gate_unverified_legal_urls

        text = GOOD + " " + BAD + " " + TRUNCATED
        r = audit_legal_draft(text, POOL)
        gated = gate_unverified_legal_urls(text, POOL)
        self.assertEqual(r.url_issue_count, 2)
        self.assertIn("(https://juris.ph/case/abc)", gated)
        self.assertNotIn("zzz-made-up", gated.replace("Manalo Jurisprudence", ""))

    def test_citables_pair_titles_with_urls(self):
        self.assertEqual(
            collect_tool_result_citables(POOL),
            [("Manalo v. Republic", "https://juris.ph/case/abc"), ("RA 11232", "https://juris.ph/republic-act/ra1")],
        )


class ContradictionSweepTests(unittest.TestCase):
    def test_counts_probative_phrasings(self):
        text = (
            "The crane logger is more reliable than the struck-through daily-log entry. "
            "The contemporaneous email is preferred over the later reconstruction. "
            "D08 Version B outweighs Version A."
        )
        self.assertEqual(count_contradiction_resolutions(text), 3)

    def test_zero_for_text_with_no_probative_language(self):
        self.assertEqual(count_contradiction_resolutions("The parties dispute the timeline."), 0)

    def test_check_disabled_when_threshold_is_zero(self):
        r = audit_legal_draft("no probative language at all", POOL, min_contradiction_resolutions=0)
        self.assertFalse(r.contradiction_deficit)
        self.assertFalse(r.has_issues)

    def test_deficit_flagged_below_threshold(self):
        r = audit_legal_draft(GOOD, POOL, min_contradiction_resolutions=6)
        self.assertTrue(r.contradiction_deficit)
        self.assertTrue(r.has_issues)
        self.assertIn("0/6 contradictions resolved", r.summary())

    def test_no_deficit_once_threshold_is_met(self):
        text = " X is more probative than Y." * 6
        r = audit_legal_draft(text, POOL, min_contradiction_resolutions=6)
        self.assertFalse(r.contradiction_deficit)
        self.assertFalse(r.has_issues)

    def test_feedback_includes_contradiction_sweep_guidance_when_deficient(self):
        r = audit_legal_draft(GOOD, POOL, min_contradiction_resolutions=6)
        msg = build_verifier_feedback(r)
        self.assertIn("Contradiction sweep", msg)
        self.assertIn("0", msg)

    def test_feedback_omits_contradiction_section_when_check_disabled(self):
        r = audit_legal_draft(GOOD, POOL, min_contradiction_resolutions=0)
        msg = build_verifier_feedback(r)
        self.assertNotIn("Contradiction sweep", msg)


class FeedbackTests(unittest.TestCase):
    def test_feedback_lists_failures_and_allowed_pool(self):
        r = audit_legal_draft(BAD + "\n" + BAD_QUOTE, POOL)
        msg = build_verifier_feedback(r)
        self.assertTrue(msg.startswith("[VERIFIER"))
        self.assertIn("zzz-made-up", msg)
        self.assertIn("mandamus lies", msg)
        self.assertIn("Manalo v. Republic — https://juris.ph/case/abc", msg)
        self.assertIn("Do not mention this check", msg)

    def test_allowed_pool_capped(self):
        pool = [{"title": f"T{i}", "url": f"https://juris.ph/case/{i}"} for i in range(40)]
        r = audit_legal_draft(BAD, pool)
        msg = build_verifier_feedback(r, max_allowed=5)
        self.assertIn("and 35 more", msg)


class NamedAuthorityTests(unittest.TestCase):
    def test_a_v_b_forms(self):
        q = "Apply R v Sussex Justices and Caparo Industries plc v Dickman here."
        self.assertEqual(extract_named_authorities(q), ["R v Sussex Justices", "Caparo Industries plc v Dickman"])

    def test_sentence_leading_word_stripped(self):
        self.assertEqual(extract_named_authorities("In Donoghue v Stevenson the court held..."), ["Donoghue v Stevenson"])

    def test_trailing_connector_not_captured(self):
        self.assertEqual(
            extract_named_authorities("What did Donoghue v Stevenson and the Caparo test decide?"),
            ["Donoghue v Stevenson"],
        )

    def test_parenthetical_semicolon_list(self):
        q = "Does the exception apply where the solicitor refused to advise (Donoghue; Caparo; Hedley Byrne)?"
        self.assertEqual(extract_named_authorities(q), ["Donoghue", "Caparo", "Hedley Byrne"])

    def test_slash_pair_and_purposes(self):
        q = "Address the Hedley/Caparo line and whether this was an obvious mistake for Denton purposes."
        self.assertEqual(extract_named_authorities(q), ["Hedley", "Caparo", "Denton"])

    def test_ordinary_client_questions_yield_nothing(self):
        for q in [
            "My landlord in England and Wales served a section 21 notice (Housing Act 1988; Deregulation Act 2015).",
            "Can I appeal to the Employment Tribunal? The Crown Court (Leeds) hearing is next week.",
            "Please review the contract (Parts 1-3; Schedule 2) and the invoice.",
            "I want to sue my employer, Meridian Structures Ltd, for unfair dismissal.",
            "",
        ]:
            self.assertEqual(extract_named_authorities(q), [], q)

    def test_missing_uses_distinctive_tokens_case_insensitively(self):
        names = extract_named_authorities("(Donoghue; Caparo; Hedley Byrne)")
        self.assertEqual(missing_named_authorities("the DONOGHUE principle and Hedley Byrne apply", names), ["Caparo"])

    def test_either_party_short_form_counts_for_a_v_b(self):
        names = extract_named_authorities("Consider Caparo Industries plc v Dickman.")
        self.assertEqual(missing_named_authorities("Dickman confirms the three-stage test.", names), [])
        self.assertEqual(missing_named_authorities("Caparo confirms the three-stage test.", names), [])
        self.assertEqual(missing_named_authorities("Some other case confirms the test.", names), names)

    def test_crown_side_never_counts(self):
        names = extract_named_authorities("Apply R v Sussex Justices.")
        self.assertEqual(missing_named_authorities("R v Somebody Else is the leading case.", names), names)

    def test_no_names_means_no_check(self):
        self.assertEqual(missing_named_authorities("anything", []), [])
        r = audit_legal_draft(GOOD, POOL)
        self.assertEqual(r.missing_authorities, [])
        self.assertFalse(r.has_issues)

    def test_audit_flags_missing_and_feedback_explains(self):
        names = ["Donoghue v Stevenson", "Caparo"]
        r = audit_legal_draft(GOOD + " Caparo applies.", POOL, named_authorities=names)
        self.assertEqual(r.missing_authorities, ["Donoghue v Stevenson"])
        self.assertTrue(r.has_issues)
        self.assertIn("1 user-named authority(ies) not addressed", r.summary())
        fb = build_verifier_feedback(r)
        self.assertIn("- Donoghue v Stevenson", fb)
        self.assertIn("WITHOUT a hyperlink", fb)
        self.assertNotIn("- Caparo", fb)

    def test_feedback_omits_section_when_all_addressed(self):
        r = audit_legal_draft(GOOD + " Donoghue and Caparo both apply.", POOL, named_authorities=["Donoghue", "Caparo"])
        self.assertFalse(r.has_issues)
        self.assertNotIn("user's question itself names", build_verifier_feedback(r))


class MakeVerifierTests(unittest.TestCase):
    def _state(self):
        return SimpleNamespace(last_search_legal_results=list(POOL))

    def test_clean_draft_returns_none(self):
        verify = make_legal_verifier(self._state(), max_rounds=1)
        self.assertIsNone(verify(GOOD, 0))

    def test_query_named_authority_missing_triggers_feedback(self):
        verify = make_legal_verifier(self._state(), max_rounds=1, query="How does Donoghue v Stevenson apply?")
        fb = verify(GOOD, 0)
        self.assertIsNotNone(fb)
        self.assertIn("not addressed", fb.summary)
        self.assertIn("Donoghue v Stevenson", fb.message)

    def test_query_named_authority_present_is_clean(self):
        verify = make_legal_verifier(self._state(), max_rounds=1, query="How does Donoghue v Stevenson apply?")
        self.assertIsNone(verify(GOOD + " Donoghue governs.", 0))

    def test_query_without_authorities_is_unchanged(self):
        verify = make_legal_verifier(self._state(), max_rounds=1, query="Can I appeal to the Employment Tribunal?")
        self.assertIsNone(verify(GOOD, 0))

    def test_bad_draft_returns_feedback_then_exhausts(self):
        verify = make_legal_verifier(self._state(), max_rounds=1)
        fb = verify(BAD, 0)
        self.assertIsNotNone(fb)
        self.assertIn("[VERIFIER", fb.message)
        self.assertIn("1 unverified citation link(s)", fb.summary)
        # Second round with the same problem: rounds exhausted, finalizer takes over.
        self.assertIsNone(verify(BAD, 1))

    def test_zero_rounds_disables(self):
        self.assertIsNone(make_legal_verifier(self._state(), max_rounds=0))

    def test_env_rollback_lever(self):
        with patch.dict("os.environ", {"LEGAL_VERIFY_MAX_ROUNDS": "0"}):
            self.assertIsNone(make_legal_verifier(self._state()))
        with patch.dict("os.environ", {"LEGAL_VERIFY_MAX_ROUNDS": "2"}):
            verify = make_legal_verifier(self._state())
            self.assertIsNotNone(verify(BAD, 1))
            self.assertIsNone(verify(BAD, 2))

    def _state_with_manifest(self, size):
        return SimpleNamespace(last_search_legal_results=list(POOL), case_document_manifest=[{}] * size)

    def test_contradiction_check_fires_with_case_bundle_and_thin_sweep(self):
        verify = make_legal_verifier(self._state_with_manifest(5), max_rounds=1)
        fb = verify(GOOD, 0)
        self.assertIsNotNone(fb)
        self.assertIn("Contradiction sweep", fb.message)

    def test_contradiction_check_silent_once_sweep_is_thorough(self):
        thorough = GOOD + " X is more probative than Y." * DEFAULT_MIN_CONTRADICTION_RESOLUTIONS
        verify = make_legal_verifier(self._state_with_manifest(5), max_rounds=1)
        self.assertIsNone(verify(thorough, 0))

    def test_contradiction_check_disabled_with_no_case_bundle(self):
        # No manifest attribute at all (a plain legal question, no exhibits) — must not demand
        # contradiction-resolution phrasing that makes no sense outside a document set.
        verify = make_legal_verifier(self._state(), max_rounds=1)
        self.assertIsNone(verify(GOOD, 0))

    def test_contradiction_check_disabled_with_single_document(self):
        # One document alone has nothing to be cross-checked against.
        verify = make_legal_verifier(self._state_with_manifest(1), max_rounds=1)
        self.assertIsNone(verify(GOOD, 0))

    def test_pool_read_at_call_time(self):
        """A revise round may retrieve the missing authority; the re-audit must see it."""
        state = self._state()
        verify = make_legal_verifier(state, max_rounds=1)
        self.assertIsNotNone(verify(BAD, 0))
        state.last_search_legal_results.append({"title": "Fetched", "url": "https://juris.ph/case/zzz-made-up"})
        self.assertIsNone(verify(BAD, 1))


# --- chain-level tests -------------------------------------------------------

def _cc_text_stream(text):
    delta = SimpleNamespace(content=text, tool_calls=None, function_call=None)
    return [SimpleNamespace(choices=[SimpleNamespace(delta=delta)])]


def _resp_text_stream(text):
    return [SimpleNamespace(type="response.output_text.delta", delta=text, output_index=0)]


class _FakeClient:
    """Scripted answers; records every request so tests can inspect the injected messages."""

    def __init__(self, answers, stream_factory):
        self.answers = list(answers)
        self.calls = []
        self._factory = stream_factory
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._factory(self.answers.pop(0))


def _state(client):
    st = srv.ChatState()
    st.openai_client = client
    st.last_search_legal_results = list(POOL)
    return st


def _collect(agen):
    async def run():
        out = []
        async for chunk in agen:
            out.append(chunk)
        return out

    return asyncio.run(run())


class ChainRefineTests(unittest.TestCase):
    MSGS = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]

    def _assert_second_call_saw_feedback(self, items):
        roles = [(m.get("role"), m.get("content", "")) for m in items if isinstance(m, dict)]
        self.assertEqual(roles[-2], ("assistant", BAD))
        self.assertEqual(roles[-1][0], "system")
        self.assertTrue(roles[-1][1].startswith("[VERIFIER"))

    def test_chat_completions_sync_revises_once(self):
        client = _FakeClient([BAD, GOOD], _cc_text_stream)
        state = _state(client)
        out = srv.run_function_chain(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1))
        self.assertEqual(out, GOOD)
        self.assertEqual(len(client.calls), 2)
        self._assert_second_call_saw_feedback(client.calls[1]["messages"])

    def test_intake_only_delivers_the_question_after_the_case_tool_returns(self):
        name = "create_case"
        draft, final = "Where did you work?", "When were you last paid?"
        cc_call = SimpleNamespace(function=SimpleNamespace(name=name, arguments="{}"))
        cc_delta = SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(tool_calls=[cc_call]))])
        resp_item = SimpleNamespace(type="function_call", name=name, call_id="call_1", arguments="{}")
        resp_delta = SimpleNamespace(type="response.output_item.done", item=resp_item, output_index=1)
        for chain, stream, tool_delta in (
            (srv.streaming_run_function_chain, _cc_text_stream, cc_delta),
            (legal_responses_chain.streaming_run_function_chain_responses, _resp_text_stream, resp_delta),
        ):
            with self.subTest(chain=chain.__name__), patch.object(srv, "execute_function_call", return_value={}):
                client = _FakeClient([stream(draft) + [tool_delta], stream(final)], lambda chunks: chunks)
                chunks = _collect(chain(_state(client), list(self.MSGS), max_chains=3, tools=[], auto_approval=True, persona="intake_kr"))
                delivered = chunks[chunks.index(DRAFT_DISCARD) + 1:]
                self.assertEqual("".join(c for c in delivered if not c.startswith("[TRACE]")), final)

    def test_responses_sync_revises_once(self):
        client = _FakeClient([BAD, GOOD], _resp_text_stream)
        state = _state(client)
        out = legal_responses_chain.run_function_chain_responses(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1))
        self.assertEqual(out, GOOD)
        self.assertEqual(len(client.calls), 2)
        self._assert_second_call_saw_feedback(client.calls[1]["input"])

    def test_responses_streaming_discards_draft_and_ships_revision(self):
        client = _FakeClient([BAD, GOOD], _resp_text_stream)
        state = _state(client)
        chunks = _collect(legal_responses_chain.streaming_run_function_chain_responses(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1)))
        self.assertIn(DRAFT_DISCARD, chunks)
        # What chat_stream would buffer: text after the discard, minus control/trace frames.
        after = chunks[chunks.index(DRAFT_DISCARD) + 1:]
        text = "".join(c for c in after if not c.startswith("[TRACE]"))
        self.assertEqual(text.strip(), GOOD)
        traces = [c for c in chunks if c.startswith("[TRACE]")]
        self.assertTrue(any('"phase": "start"' in t and "self_check" in t for t in traces))
        self.assertTrue(any('"phase": "result"' in t and "self_check" in t for t in traces))

    def test_chat_completions_streaming_discards_draft_and_ships_revision(self):
        client = _FakeClient([BAD, GOOD], _cc_text_stream)
        state = _state(client)
        chunks = _collect(srv.streaming_run_function_chain(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1)))
        self.assertIn(DRAFT_DISCARD, chunks)
        after = chunks[chunks.index(DRAFT_DISCARD) + 1:]
        text = "".join(c for c in after if not c.startswith("[TRACE]"))
        self.assertEqual(text.strip(), GOOD)

    def test_streaming_strips_an_inline_reason_line_not_just_a_leading_one(self):
        # Regression for a live bug (2026-11-03): the model is supposed to write REASON: as its
        # own clean line before a tool call, but sometimes runs it straight on from the answer
        # text with no line break first ("...received?REASON: internal justification"). The old
        # check only stripped REASON: when it was the very first character of the stream, so a
        # mid-line REASON: leaked straight through to the client.
        text = "Here is your answer.REASON: internal tool justification\nMore text after."
        client = _FakeClient([text], _resp_text_stream)
        state = _state(client)
        chunks = _collect(legal_responses_chain.streaming_run_function_chain_responses(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True))
        joined = "".join(chunks)
        self.assertNotIn("REASON:", joined)
        self.assertIn("Here is your answer.", joined)
        self.assertIn("More text after.", joined)

    def test_streaming_reyields_draft_when_revision_is_empty(self):
        """If the revise round produces nothing, the rejected draft must still ship
        (chat_stream dropped its buffer on DRAFT_DISCARD) so the finalizer gates it."""
        client = _FakeClient([BAD, ""], _resp_text_stream)
        state = _state(client)
        chunks = _collect(legal_responses_chain.streaming_run_function_chain_responses(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1)))
        after = chunks[chunks.index(DRAFT_DISCARD) + 1:]
        text = "".join(c for c in after if not c.startswith("[TRACE]"))
        self.assertEqual(text.strip(), BAD)

    def test_no_verifier_means_no_second_call(self):
        client = _FakeClient([BAD], _cc_text_stream)
        state = _state(client)
        out = srv.run_function_chain(state, list(self.MSGS), max_chains=5, tools=[], auto_approval=True)
        self.assertEqual(out, BAD)
        self.assertEqual(len(client.calls), 1)

    def test_draft_on_last_research_iteration_still_gets_revised(self):
        """The reserved iteration: max_chains=1 means one research iteration, but a
        verifier-driven revise round may still use the extra slot."""
        client = _FakeClient([BAD, GOOD], _cc_text_stream)
        state = _state(client)
        out = srv.run_function_chain(state, list(self.MSGS), max_chains=1, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1))
        self.assertEqual(out, GOOD)
        self.assertEqual(len(client.calls), 2)

    def test_reserved_iteration_not_usable_for_more_research(self):
        """Without a revise round in flight, the loop must stop at max_chains (tool cap unchanged)."""
        client = _FakeClient([GOOD, "unused"], _cc_text_stream)
        state = _state(client)
        out = srv.run_function_chain(state, list(self.MSGS), max_chains=1, tools=[], auto_approval=True, verify=make_legal_verifier(state, max_rounds=1))
        self.assertEqual(out, GOOD)
        self.assertEqual(len(client.calls), 1)


class PhPoolAccumulationTests(unittest.TestCase):
    """execute_function_call must never wipe earlier search rows or vetted get_* entries
    when the model runs another search — the live failure mode behind 17-20 demoted
    citations per PH turn."""

    def _run(self, session_id, name, result):
        with patch.dict(srv.__dict__, {name: lambda **kw: result}):
            return srv.execute_function_call({"name": name, "arguments": "{}"}, session_id=session_id)

    def test_second_search_keeps_first_search_rows_and_vetted_entries(self):
        sid = "pool-accumulate"
        state = srv.ChatState()
        srv._context.sessions[sid] = state
        try:
            self._run(sid, "search_jurisprudence", {"success": True, "results": [{"id": "a", "url": "https://juris.ph/case/a"}]})
            self._run(sid, "get_case", {"success": True, "id": "a", "title": "A", "url": "https://juris.ph/case/a", "type": "jurisprudence"})
            self._run(sid, "search_jurisprudence", {"success": True, "results": [{"id": "b", "url": "https://juris.ph/case/b"}, {"id": "a", "url": "https://juris.ph/case/a"}]})
            urls = [r.get("url") for r in state.last_search_legal_results]
            self.assertEqual(urls, ["https://juris.ph/case/a", "https://juris.ph/case/a", "https://juris.ph/case/b"])
            # Vetted get_case entry survives and the duplicate search row for "a" was not re-added.
            self.assertTrue(any(r.get("title") == "A" for r in state.last_search_legal_results))
        finally:
            srv._context.sessions.pop(sid, None)


if __name__ == "__main__":
    unittest.main()
