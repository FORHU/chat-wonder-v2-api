"""Unit + regression tests for confidence.py and its integration points.

The regression test in ChatWonderStreamingTests is the one that matters most: it drives
the_server.py's real streaming_run_function_chain with fake logprobs and asserts the exact
failure mode from the project's handoff notes cannot recur -- [CONF] frames must never
accumulate into full_response, the way an earlier attempt's [METRIC] frames did (that bug sent
the whole buffered legal answer as one unparseable blob and dropped the connection).
"""

import asyncio
import json
import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import confidence
import model_registry
import the_server as srv


# ---------------------------------------------------------------------------
# confidence.token_entropy
# ---------------------------------------------------------------------------

class TokenEntropyTests(unittest.TestCase):
    def test_bounded_by_ln5(self):
        # Five equally likely candidates is the maximum-entropy case for a top-5 renormalized
        # distribution -- H = ln(5) exactly.
        equal_logprob = math.log(0.2)
        h = confidence.token_entropy([equal_logprob] * 5)
        self.assertAlmostEqual(h, confidence.LN5, places=6)

    def test_confident_token_has_low_entropy(self):
        # One candidate overwhelmingly likely, four negligible -> entropy near zero.
        h = confidence.token_entropy([-0.001, -12.0, -14.0, -15.0, -16.0])
        self.assertLess(h, 0.05)

    def test_empty_or_non_finite_returns_none(self):
        self.assertIsNone(confidence.token_entropy([]))
        self.assertIsNone(confidence.token_entropy([float("nan"), float("inf"), None]))
        self.assertIsNone(confidence.token_entropy(None))

    def test_matches_preprint_eq1_on_real_gpt4o_mini_top5(self):
        # Top-5 log-probs recorded from a live gpt-4o-mini token (2026-11-10). Eq. 1 written
        # independently in log-sum-exp form: q_i = exp(z_i - LSE(z)), H = -sum q_i ln q_i.
        # Log-probs differ from logits only by a constant, which cancels in q.
        lps = [-0.0062, -5.5062, -6.2562, -9.0062, -9.8812]
        m = max(lps)
        lse = m + math.log(sum(math.exp(l - m) for l in lps))
        expected = -sum(math.exp(l - lse) * (l - lse) for l in lps)
        self.assertAlmostEqual(confidence.token_entropy(lps), expected, places=9)

    def test_is_invariant_to_a_constant_logit_shift(self):
        # Pre-temperature log-probs and raw logits differ by a per-token constant; Eq. 1 must
        # give the same H for both, which is why top_logprobs is a valid input at all.
        lps = [-0.3, -1.6, -2.2, -2.9, -4.0]
        self.assertAlmostEqual(confidence.token_entropy(lps),
                               confidence.token_entropy([l - 0.7 for l in lps]), places=9)

    def test_renormalizes_unlike_the_reference_remote_path(self):
        # The Thermo Chat reference's remote path sums raw probabilities WITHOUT renormalizing
        # (a partial-sum surprisal, unbounded relative to ln5). This module must renormalize:
        # three low-probability candidates still produce an entropy <= ln(3) once renormalized.
        h = confidence.token_entropy([-5.0, -5.0, -5.0])
        self.assertLessEqual(h, math.log(3) + 1e-6)


# ---------------------------------------------------------------------------
# confidence.group_words / entropy_payload
# ---------------------------------------------------------------------------

class GroupWordsTests(unittest.TestCase):
    def test_splits_on_leading_whitespace(self):
        entries = [("Hello", 0.1), (",", 0.2), (" world", 0.9), ("!", 0.05)]
        words = confidence.group_words(entries)
        self.assertEqual([w["w"] for w in words], ["Hello,", "world!"])

    def test_word_score_is_max_not_mean(self):
        # Matches the Thermo Chat reference's own display rule (and the preprint): a word's
        # score is the MAX entropy among its tokens, never an average.
        entries = [(" liab", 0.1), ("ility", 0.9)]
        words = confidence.group_words(entries)
        self.assertEqual(len(words), 1)
        self.assertAlmostEqual(words[0]["h"], 0.9)
        self.assertEqual(words[0]["n"], 2)

    def test_tokens_with_no_measured_entropy_are_none(self):
        entries = [(" word", None)]
        words = confidence.group_words(entries)
        self.assertIsNone(words[0]["h"])
        self.assertIsNone(words[0]["hn"])

    def test_empty_entries_produce_no_words(self):
        self.assertEqual(confidence.group_words([]), [])

    def test_entropy_payload_shape(self):
        payload = confidence.entropy_payload([(" hi", 0.5)])
        self.assertEqual(payload["unit"], "nats")
        self.assertEqual(payload["metric_source"], "top5_renormalized")
        self.assertAlmostEqual(payload["ceiling"], round(confidence.LN5, 4))
        self.assertEqual(len(payload["words"]), 1)

    def test_entropy_payload_none_when_nothing_measured(self):
        self.assertIsNone(confidence.entropy_payload([]))
        self.assertIsNone(confidence.entropy_payload(None))


# ---------------------------------------------------------------------------
# confidence.to_live_frame / to_frame — exact frame shape the websocket guards match on
# ---------------------------------------------------------------------------

class FrameShapeTests(unittest.TestCase):
    def test_live_frame_round_trips(self):
        frame = confidence.to_live_frame(" liability", 0.84)
        self.assertTrue(frame.startswith("[CONF]"))
        self.assertTrue(frame.endswith("[/CONF]"))
        body = json.loads(frame[len("[CONF]"):-len("[/CONF]")])
        self.assertEqual(body["token"], " liability")
        self.assertAlmostEqual(body["h"], 0.84)

    def test_build_payload_round_trips_through_to_frame(self):
        spans = [confidence.Span(quote="x", tier="UNSOURCED", source="provenance", why="no overlap")]
        payload = confidence.build_payload("legal", "gpt-5.6-luna", spans, checked=True)
        frame = confidence.to_frame(payload)
        parsed = json.loads(frame)
        self.assertEqual(parsed["type"], "confidence")
        self.assertEqual(parsed["spans"][0]["tier"], "UNSOURCED")


class CoverageHonestyTests(unittest.TestCase):
    """coverage is the field a client-facing UI reads to decide whether to say "shading
    unavailable" — these three states must stay distinguishable."""

    def test_none_when_nothing_ran(self):
        payload = confidence.build_payload("intake", "gpt-5.6-luna", [], checked=False, tokens=None)
        self.assertEqual(payload["coverage"], "none")

    def test_partial_when_only_one_signal_ran(self):
        payload = confidence.build_payload("legal", "gpt-4o-mini", [], checked=True, tokens=None)
        self.assertEqual(payload["coverage"], "partial")

    def test_full_when_both_signals_ran(self):
        payload = confidence.build_payload(
            "legal", "gpt-4o-mini", [], checked=True, tokens={"unit": "nats", "words": []},
        )
        self.assertEqual(payload["coverage"], "full")

    def test_clean_answer_with_no_issues_is_not_none(self):
        # A checked answer with zero flagged spans must read as "classified, nothing to flag"
        # (partial/full), never as "none" (which means the check never ran) — an empty span
        # list alone cannot distinguish these, which is exactly why `checked` is a separate
        # argument.
        payload = confidence.build_payload("legal_uk", "gpt-5.6-luna", [], checked=True)
        self.assertNotEqual(payload["coverage"], "none")


# ---------------------------------------------------------------------------
# confidence.provenance_spans — the formula (replaces judge-based attribution/self-consistency)
# ---------------------------------------------------------------------------

class ProvenanceSpansTests(unittest.TestCase):
    def test_a_citation_dense_answer_still_gets_provenance_coverage(self):
        # The actual bug, reproduced at the provenance_spans level (not just _candidate_sentences):
        # a real legal_uk answer where EVERY line carries an inline citation link previously
        # returned the EMPTY LIST for the whole answer -- not partial coverage, zero -- because
        # the old whole-line skip left _candidate_sentences with nothing at all, and
        # provenance_spans' own "if not sentences: return spans" contract then short-circuited.
        # That silently dropped the confidence view entirely for citation-dense answers,
        # independent of which model wrote them.
        text = (
            'Under <a href="https://x.gov.uk/era-s98">section 98 ERA 1996</a> a dismissal must '
            'have a fair reason.\n'
            'The tribunal in <a href="https://x.gov.uk/case1">Smith v Jones</a> confirmed this '
            'test applies here.\n'
        )
        spans = confidence.provenance_spans(text, [])
        self.assertTrue(spans, "a citation-dense answer must still get provenance coverage")

    SOURCES = [
        "Section 103A of the Employment Rights Act 1996 provides that a dismissal is "
        "automatically unfair if the reason, or principal reason, for the dismissal is that "
        "the employee made a protected disclosure.",
    ]

    def test_near_verbatim_sentence_is_quoted(self):
        text = (
            "Section 103A of the Employment Rights Act 1996 provides that a dismissal is "
            "automatically unfair if the reason, or principal reason, for the dismissal is "
            "that the employee made a protected disclosure."
        )
        spans = confidence.provenance_spans(text, self.SOURCES)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].tier, "QUOTED")

    def test_paraphrase_with_shared_vocabulary_is_sourced(self):
        text = "Dismissal is automatically unfair under section 103A if the principal reason was a protected disclosure by the employee."
        spans = confidence.provenance_spans(text, self.SOURCES)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].tier, "SOURCED")

    def test_unrelated_sentence_is_unsourced(self):
        text = "I personally think the claimant has a reasonably strong case on the facts described."
        spans = confidence.provenance_spans(text, self.SOURCES)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].tier, "UNSOURCED")

    def test_no_sources_at_all_everything_is_unsourced(self):
        # The entire point: an answer with nothing retrieved still gets a tier on every
        # sentence, unlike the old citation/attribution mechanisms which produced nothing.
        text = "Paris is the capital of France. It has a population of over two million."
        spans = confidence.provenance_spans(text, [])
        self.assertEqual(len(spans), 2)
        self.assertTrue(all(s.tier == "UNSOURCED" for s in spans))

    def test_every_sentence_gets_a_tier_none_omitted(self):
        text = "## Summary\n\nFirst point here about something unrelated. Second point also unrelated."
        spans = confidence.provenance_spans(text, self.SOURCES)
        # Heading + 2 sentences = 3 candidates, all three must appear.
        self.assertEqual(len(spans), 3)

    def test_citation_anchor_is_stripped_but_its_lines_prose_still_a_candidate(self):
        # The anchor's own text is left to quoted_citation_spans (href-matched) -- a sentence
        # spanning INTO an embedded <a> can't be matched as one contiguous text node after
        # rendering. But the anchor is cut out of the line, not the whole line: a citation-dense
        # answer (every line carrying a link) must not lose ALL provenance coverage this way --
        # found live, 2026-11-19, on two real legal_uk turns (confirmed model-independent).
        text = 'See <a href="https://x.gov.uk/s1">Some Act Law</a> for the rule, which applies broadly.'
        self.assertEqual(confidence._candidate_sentences(text), ["See for the rule, which applies broadly."])

    def test_a_line_that_is_nothing_but_a_citation_anchor_contributes_no_sentence(self):
        text = '<a href="https://x.gov.uk/s1">Some Act Law</a>'
        self.assertEqual(confidence._candidate_sentences(text), [])

    def test_markdown_link_with_bracketed_neutral_citation_is_unwrapped(self):
        # Found live (frustration answer): "[2010]" inside the link label stopped the old
        # [^\]]+ pattern, leaving raw markdown in the quote so it never matched the DOM.
        text = ("The High Court described it as the “construction test”. "
                "[*Gold Group Properties Ltd v BDW Trading Ltd* [2010] EWHC (Tcc) 323 Jurisprudence]"
                "(https://caselaw.nationalarchives.gov.uk/ewhc/tcc/2010/323)")
        sentences = confidence._candidate_sentences(text)
        # The prose sentence is clean and matchable; the link itself is left to
        # quoted_citation_spans (href-matched), same policy as embedded <a href> anchors.
        self.assertIn("The High Court described it as the “construction test”.", sentences)
        self.assertFalse(any("](" in s or "https://" in s or "Gold Group" in s for s in sentences))
        # Non-link bracketed text inside a normal line still unwraps cleanly.
        self.assertEqual(confidence._plain_for_match("[Smith [2010] UKSC 1](https://x.uk/a) applies"),
                         "Smith [2010] UKSC 1 applies")

    def test_ordered_list_marker_is_stripped(self):
        # marked renders "1. " as <ol> numbering, not text -- keeping it made the quote unmatchable.
        sentences = confidence._candidate_sentences("1. The employee must have two years' service.\n2) Then claim.")
        self.assertIn("The employee must have two years' service.", sentences)
        self.assertIn("Then claim.", sentences)

    def test_table_row_splits_into_matchable_cells(self):
        text = "| Event | Date |\n| --- | --- |\n| Dismissal | 1 March |"
        sentences = confidence._candidate_sentences(text)
        self.assertIn("Event", sentences)
        self.assertIn("Dismissal", sentences)
        self.assertIn("1 March", sentences)
        self.assertNotIn("---", sentences)

    def test_quotes_match_what_marked_parse_actually_renders(self):
        text = "## Summary\n\nThe **cap** applies here but is not drawn from any source."
        spans = confidence.provenance_spans(text, [])
        quotes = [s.quote for s in spans]
        self.assertIn("Summary", quotes)  # "##" stripped
        self.assertTrue(any("The cap applies here" in q for q in quotes))  # "**" stripped

    def test_empty_text_returns_nothing(self):
        self.assertEqual(confidence.provenance_spans("", self.SOURCES), [])

    def test_long_enough_substring_is_quoted(self):
        text = "The employer agreed to settle the claim in full within fourteen days of the hearing."
        spans = confidence.provenance_spans(text, [text])
        self.assertEqual(spans[0].tier, "QUOTED")

    def test_elided_quotation_is_quoted_when_every_part_is_in_one_source(self):
        # Found live: a blockquote of Lord Radcliffe's dictum opened with "“…" and so never
        # verbatim-matched the judgment text it was copied from.
        src = ("Frustration occurs whenever the law recognises that without default of either party a "
               "contractual obligation has become incapable of being performed because the circumstances "
               "would render it a thing radically different from that which was undertaken by the contract.")
        quote = ("“…frustration occurs whenever the law recognises that without default of either party a "
                 "contractual obligation has become incapable of being performed … a thing radically "
                 "different from that which was undertaken by the contract.”")
        self.assertEqual(confidence.provenance_spans(quote, [src])[0].tier, "QUOTED")

    def test_quotation_is_quoted_when_the_source_snippet_is_truncated(self):
        # Found live: the only copy of Lord Radcliffe's dictum was a grep snippet cut mid-word
        # ("eing performed because ..."), so the full quotation never matched whole and came
        # out SOURCED, while its short last sentence went green.
        snippet = ("eing performed because the circumstances in which performance is called for would "
                   "render it a thing radically different from that which was undertaken by the contract. "
                   "non haec in foedera veni.")
        quote = ("“Frustration occurs whenever the law recognises that without default of either party a "
                 "contractual obligation has become incapable of being performed because the circumstances "
                 "in which performance is called for would render it a thing radically different from that "
                 "which was undertaken by the contract.”")
        self.assertEqual(confidence.provenance_spans(quote, [snippet])[0].tier, "QUOTED")

    def test_short_shared_phrase_in_a_long_sentence_is_not_quoted(self):
        src = "The court applied the radically different test to the facts before it in some detail."
        sentence = ("Applying the radically different test, I think a tribunal would probably decide that the "
                    "lease survives, because the tenant can still occupy most of the premises for its business.")
        self.assertNotEqual(confidence.provenance_spans(sentence, [src])[0].tier, "QUOTED")

    def test_elided_quotation_split_across_sources_is_not_quoted(self):
        a = "The contract was signed by both parties in London on the first day of March."
        b = "Payment was due within thirty days of delivery of the goods to the warehouse."
        quote = "the contract was signed by both parties in London … payment was due within thirty days of delivery"
        self.assertNotEqual(confidence.provenance_spans(quote, [a, b])[0].tier, "QUOTED")

    def test_short_sentence_is_never_quoted_even_if_substring_coincidence(self):
        # QUOTE_MIN_CHARS guards against a short, generic phrase registering as a "quotation"
        # purely by coincidental overlap.
        short_spans = confidence.provenance_spans("It is.", ["It is a well established principle of law."])
        self.assertNotEqual(short_spans[0].tier, "QUOTED")


class QuotedCitationSpansTests(unittest.TestCase):
    POOL = [{"id": "abc", "title": "Manalo v. Republic", "url": "https://juris.ph/case/abc"}]
    ANCHOR_OK = '<a href="https://juris.ph/case/abc" class="legal-ref jurisprudence">Manalo Jurisprudence</a>'
    ANCHOR_BAD = '<a href="https://juris.ph/case/zzz-made-up" class="legal-ref jurisprudence">Fake Jurisprudence</a>'

    def test_resolved_link_is_quoted(self):
        spans = confidence.quoted_citation_spans(f"See {self.ANCHOR_OK}.", self.POOL)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].tier, "QUOTED")
        self.assertEqual(spans[0].ref, "https://juris.ph/case/abc")

    def test_unresolved_link_produces_no_span(self):
        # Exactly three tiers now, no separate "flagged as wrong" case — an unresolved link
        # simply gets nothing here (its surrounding sentence, if any, falls to provenance_spans).
        spans = confidence.quoted_citation_spans(f"See {self.ANCHOR_BAD}.", self.POOL)
        self.assertEqual(spans, [])

    def test_resolved_markdown_citation_link_is_quoted(self):
        # Found live: UK answers can carry citations as markdown links (the form the UK
        # regression suite's _CITATION_LINK also accepts), never as legal-ref <a> HTML.
        md = "See [*Manalo v. Republic* [2010] 1 Jurisprudence](https://juris.ph/case/abc)."
        spans = confidence.quoted_citation_spans(md, self.POOL)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].ref, "https://juris.ph/case/abc")
        self.assertEqual(spans[0].quote, "Manalo v. Republic [2010] 1 Jurisprudence")

    def test_markdown_citation_label_with_unbalanced_emphasis_is_clean(self):
        md = "See [*Manalo v. Republic [2010] 1 Jurisprudence](https://juris.ph/case/abc)."
        spans = confidence.quoted_citation_spans(md, self.POOL)
        self.assertEqual(spans[0].quote, "Manalo v. Republic [2010] 1 Jurisprudence")

    def test_unresolved_markdown_citation_link_produces_no_span(self):
        md = "See [Fake Jurisprudence](https://juris.ph/case/zzz-made-up)."
        self.assertEqual(confidence.quoted_citation_spans(md, self.POOL), [])

    def test_empty_text_returns_nothing(self):
        self.assertEqual(confidence.quoted_citation_spans("", self.POOL), [])

    def test_fails_open_on_bad_search_results(self):
        # Must never raise regardless of what search_results looks like.
        spans = confidence.quoted_citation_spans(f"See {self.ANCHOR_OK}.", None)
        self.assertEqual(spans, [])


# ---------------------------------------------------------------------------
# model_registry.supports_logprobs
# ---------------------------------------------------------------------------

class SupportsLogprobsTests(unittest.TestCase):
    def test_capable_models(self):
        self.assertTrue(model_registry.supports_logprobs("gpt-4o-mini"))
        self.assertTrue(model_registry.supports_logprobs("gpt-4.1-mini"))
        self.assertTrue(model_registry.supports_logprobs("deepseek-chat"))

    def test_incapable_models(self):
        # The exact models this feature exists to work around — see confidence.py's docstring.
        self.assertFalse(model_registry.supports_logprobs("gpt-5.6-luna"))
        self.assertFalse(model_registry.supports_logprobs("gpt-5.6-terra"))
        self.assertFalse(model_registry.supports_logprobs("deepseek-reasoner"))

    def test_unknown_model_is_incapable_allowlist_not_denylist(self):
        self.assertFalse(model_registry.supports_logprobs("some-future-model-nobody-has-vetted"))
        self.assertFalse(model_registry.supports_logprobs(None))
        self.assertFalse(model_registry.supports_logprobs(""))

    def test_shape_chat_args_strips_logprobs_for_incapable_model(self):
        args = {"model": "gpt-5.6-luna", "logprobs": True, "top_logprobs": 5}
        out = model_registry.shape_chat_args("gpt-5.6-luna", args)
        self.assertNotIn("logprobs", out)
        self.assertNotIn("top_logprobs", out)

    def test_shape_chat_args_keeps_logprobs_for_capable_model(self):
        args = {"model": "gpt-4o-mini", "logprobs": True, "top_logprobs": 5}
        out = model_registry.shape_chat_args("gpt-4o-mini", args)
        self.assertIn("logprobs", out)


# ---------------------------------------------------------------------------
# Regression: the exact failure mode from the project handoff notes
# ---------------------------------------------------------------------------

def _logprob_tok(token_text, logprobs):
    return SimpleNamespace(token=token_text, top_logprobs=[SimpleNamespace(logprob=lp) for lp in logprobs])


def _cc_stream_with_logprobs(words_and_logprobs):
    """One SimpleNamespace chunk per word, each carrying a one-token logprobs.content list —
    the shape the_server.py's streaming loop reads via chunk.choices[0].logprobs.content."""
    chunks = []
    for text, logprobs in words_and_logprobs:
        delta = SimpleNamespace(content=text, tool_calls=None, function_call=None)
        lp = SimpleNamespace(content=[_logprob_tok(text, logprobs)])
        chunks.append(SimpleNamespace(choices=[SimpleNamespace(delta=delta, logprobs=lp)]))
    return chunks


class _FakeClient:
    def __init__(self, chunks):
        self._chunks = chunks
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return list(self._chunks)


def _collect(agen):
    async def run():
        out = []
        async for chunk in agen:
            out.append(chunk)
        return out

    return asyncio.run(run())


class ChatWonderStreamingTests(unittest.TestCase):
    """Drives the real streaming_run_function_chain (not a reimplementation of it) with fake
    logprobs, against a model_registry patch that makes it "telemetry-capable" regardless of
    which model name the test happens to use."""

    WORDS = [(" The", [-0.1, -3.0, -4.0]), (" answer", [-0.05, -5.0]), (" is", [-0.01, -8.0]), (" clear.", [-0.02])]

    def _run(self, confidence_live, confidence_spans_env="true"):
        chunks = _cc_stream_with_logprobs(self.WORDS)
        client = _FakeClient(chunks)
        state = srv.ChatState()
        state.openai_client = client
        state.confidence_live = confidence_live
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        with patch.dict(os.environ, {"CONFIDENCE_SPANS": confidence_spans_env}):
            with patch.object(model_registry, "supports_logprobs", return_value=True):
                out = _collect(srv.streaming_run_function_chain(state, msgs, max_chains=5, tools=[], auto_approval=True))
        return out, state, client

    def test_conf_frames_never_reach_full_response(self):
        """The regression for the documented prior failure: [METRIC] frames with no `continue`
        guard accumulated into full_response, and the legal path's single final send() then
        contained hundreds of interleaved tags — JSON.parse on the client read from the first
        opening tag to the last closing tag across the WHOLE response, failed silently, and the
        connection dropped mid-send. This asserts the generator itself never conflates the two:
        every [CONF] frame is a standalone yield, and the text-only reconstruction (what
        chat_stream's websocket loop would accumulate into full_response) contains no [CONF]."""
        out, state, client = self._run(confidence_live=True)
        conf_frames = [c for c in out if c.startswith("[CONF]")]
        self.assertTrue(len(conf_frames) > 0, "expected live [CONF] frames when confidence_live=True")
        for frame in conf_frames:
            self.assertTrue(frame.endswith("[/CONF]"))
            json.loads(frame[len("[CONF]"):-len("[/CONF]")])  # must be valid, self-contained JSON
        full_response = "".join(c for c in out if not c.startswith("[CONF]") and not c.startswith("[TRACE]"))
        self.assertNotIn("[CONF]", full_response)
        self.assertEqual(full_response, "".join(w for w, _ in self.WORDS))

    def test_no_live_frames_when_confidence_live_false(self):
        out, state, client = self._run(confidence_live=False)
        self.assertEqual([c for c in out if c.startswith("[CONF]")], [])
        # Entropy is still captured for the post-__END__ envelope even without live frames.
        self.assertTrue(len(state.confidence_tokens) > 0)

    def test_confidence_tokens_built_from_logprobs_token_not_delta_text(self):
        out, state, client = self._run(confidence_live=False)
        token_texts = [t for t, _h in state.confidence_tokens]
        self.assertEqual(token_texts, [w for w, _ in self.WORDS])

    def test_disabled_flag_requests_no_logprobs_and_emits_nothing(self):
        out, state, client = self._run(confidence_live=True, confidence_spans_env="false")
        self.assertEqual([c for c in out if c.startswith("[CONF]")], [])
        for call in client.calls:
            self.assertNotIn("logprobs", call)
            self.assertNotIn("top_logprobs", call)

    def test_incapable_model_requests_no_logprobs(self):
        """With the real (unpatched) supports_logprobs, gpt-5.6-luna must never get a logprobs
        request even if confidence_live is set — the request-field opt-in only takes effect on
        a model that can actually honor it."""
        chunks = _cc_stream_with_logprobs(self.WORDS)
        client = _FakeClient(chunks)
        state = srv.ChatState()
        state.openai_client = client
        state.confidence_live = True
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
        out = _collect(srv.streaming_run_function_chain(
            state, msgs, max_chains=5, tools=[], auto_approval=True, model="gpt-5.6-luna",
        ))
        self.assertEqual([c for c in out if c.startswith("[CONF]")], [])
        for call in client.calls:
            self.assertNotIn("logprobs", call)

    def test_state_generated_never_contains_conf(self):
        """End-to-end check of ChatState.__getstate__'s hygiene: confidence_tokens must not
        survive a pickle, matching the per-turn-only lifetime the plan specifies."""
        out, state, client = self._run(confidence_live=True)
        pickled_state = state.__getstate__()
        self.assertIsNone(pickled_state["confidence_tokens"])


class LongAnswerCoverageTests(unittest.TestCase):
    """Found live (2026-11-10): a 31K-char UK answer had 407 text blocks but only the first 80
    sentences were ever scored, leaving everything below the first screenful unshaded -- which
    reads as "never checked", the exact failure _candidate_sentences' docstring forbids."""

    def test_every_sentence_of_a_long_answer_gets_a_span(self):
        text = "\n".join(f"- Point number {i} about unfair dismissal." for i in range(300))
        spans = confidence.provenance_spans(text, ["unfair dismissal rules"])
        self.assertEqual(len(spans), 300)

    def test_a_citation_dense_answer_at_realistic_scale_keeps_every_lines_coverage(self):
        # The real incident, at scale: an 84KB answer (bigger than the real turn that triggered
        # this) where EVERY line carries a citation anchor, same shape as a well-sourced UK legal
        # answer after _format_legal_citation_links runs. Confirmed against the actual pre-fix
        # confidence.py (git show f82e138:confidence.py) that this exact input returned 0 spans
        # there -- this isn't a synthetic edge case, it's the real failure mode reproduced at the
        # real scale.
        lines = [
            f'Point {i}: under <a href="https://www.legislation.gov.uk/ukpga/1996/18/section/98">'
            f'section 98 ERA 1996</a> the dismissal for reason {i} must still be fair in all the '
            f'circumstances, as confirmed in <a href="https://caselaw.nationalarchives.gov.uk/case/{i}">'
            f'Smith v Employer {i}</a>.'
            for i in range(300)
        ]
        text = "\n".join(lines)
        self.assertGreater(len(text), 80_000)
        spans = confidence.provenance_spans(text, ["section 98 era 1996 fair dismissal circumstances"])
        self.assertEqual(len(spans), len(lines), "every citation-carrying line must still produce a span")


class ConfidenceSourcesTests(unittest.TestCase):
    """Found live (2026-11-10): 67 of 71 spans on a UK answer were UNSOURCED because the corpus
    was only search-row title+snippet ("The right.", "General."), while the model had actually
    read full statute text via legislation_get_section -- text already sitting in the pool."""

    def _state(self, pool):
        return SimpleNamespace(last_search_legal_results=pool, case_documents=None, prompt=[])

    def test_uk_section_full_text_reaches_the_corpus(self):
        section_text = ("An employee who is dismissed shall be regarded as unfairly dismissed if the "
                        "reason for the dismissal is that the employee made a protected disclosure.")
        pool = [{"title": "General.", "url": "https://www.legislation.gov.uk/ukpga/1996/18/section/103A",
                 "section": {"heading": "Protected disclosure", "content": section_text}}]
        with patch.object(srv, "exhibit_texts", return_value=[]):
            sources = srv._confidence_sources("legal_uk", self._state(pool))
        self.assertEqual(len(sources), 1)  # one document per pool row, so IDF stays meaningful
        self.assertIn("protected disclosure", sources[0])

    def test_research_pack_echo_and_boilerplate_are_not_sources(self):
        # Found live: get_legal_recommendation_uk returns the user's own question ("issue"), the
        # model's summary of the user ("user_context"), tool instructions ("how_to_use") and a
        # disclaimer. None is law; counting them credited the answer for repeating the question
        # or its own disclaimer.
        pool = [{
            "issue": "what is the leading case on frustration of contract",
            "user_context": "the user wants a detailed explanation and an exact quotation",
            "how_to_use": "These are search hits only, not verified statements of law.",
            "disclaimer": "This is general legal information, not legal advice.",
            "case_law": [{"title": "Davis Contractors v Fareham UDC", "snippet": "radically different test"}],
        }]
        with patch.object(srv, "exhibit_texts", return_value=[]):
            sources = srv._confidence_sources("legal_uk", self._state(pool))
        joined = " ".join(sources)
        self.assertIn("radically different test", joined)
        for leaked in ("leading case on frustration", "the user wants", "search hits only", "not legal advice"):
            self.assertNotIn(leaked, joined)

    def test_ph_get_case_reasoning_reaches_the_corpus(self):
        pool = [{"title": "People v. X", "snippet": "", "court_reasoning":
                 "The constitutional right against unreasonable searches cannot be waived by silence."}]
        with patch.object(srv, "exhibit_texts", return_value=[]):
            sources = srv._confidence_sources("legal", self._state(pool))
        self.assertTrue(any("unreasonable searches" in s for s in sources))

    def test_sentence_drawn_from_full_section_text_is_not_unsourced(self):
        section_text = ("An employee who is dismissed shall be regarded as unfairly dismissed if the "
                        "reason for the dismissal is that the employee made a protected disclosure.")
        pool = [{"title": "General.", "section": {"content": section_text}},
                {"title": "Qualifying period of employment.", "snippet": "two years continuous employment"}]
        with patch.object(srv, "exhibit_texts", return_value=[]):
            sources = srv._confidence_sources("legal_uk", self._state(pool))
        spans = confidence.provenance_spans(
            "Dismissal because the employee made a protected disclosure is automatically unfair.", sources)
        self.assertNotEqual(spans[0].tier, "UNSOURCED")

    def test_judgment_xml_and_entities_do_not_block_a_real_quotation(self):
        # Found live: National Archives judgments arrive as Akoma Ntoso XML with HTML entities,
        # so Lord Radcliffe's dictum sat between tags as "&#8220;&#8230;frustration occurs ..."
        # and the answer's verbatim quotation of it came out SOURCED instead of QUOTED.
        xml = ('<p class=quote style=margin-left:1in>&#8220;&#8230;frustration occurs whenever the law '
               'recognises that without default of either party a contractual obligation has become '
               'incapable of being performed because the circumstances in which performance is called '
               'for would render it a thing radically <i>different</i> from that which was undertaken '
               'by the contract.&#8221;<authorialnote class=footnote marker=1>')
        quote = ("“Frustration occurs whenever the law recognises that without default of either party a "
                 "contractual obligation has become incapable of being performed because the circumstances "
                 "in which performance is called for would render it a thing radically different from that "
                 "which was undertaken by the contract.”")
        self.assertEqual(confidence.provenance_spans(quote, [xml])[0].tier, "QUOTED")

    def test_markup_vocabulary_does_not_count_as_coverage(self):
        # "xmlns", "oasis", "akn" etc. are markup, not law; a sentence made of them must not be
        # credited as drawing on a source.
        xml = "<paragraph xmlns=http://docs.oasis-open.org/legaldocml/ns/akn/3.0><p>Rent is payable.</p></paragraph>"
        spans = confidence.provenance_spans("The xmlns oasis legaldocml namespace paragraph.", [xml])
        self.assertEqual(spans[0].tier, "UNSOURCED")

    def test_verbatim_match_survives_curly_quotes(self):
        # The pool corpus strips quote characters (legal_citations._normalize_quote_text); the
        # sentence side must be normalized the same way or a real quotation never matches.
        src = "The employer shall show the reason, or if more than one the principal reason, for the dismissal."
        spans = confidence.provenance_spans(
            "The employer shall show “the reason, or if more than one the principal reason”, for the dismissal.",
            [src.lower()])
        self.assertEqual(spans[0].tier, "QUOTED")


# ---------------------------------------------------------------------------
# legal_kr: Korean splitter, verbatim check, model labelling, citation spans
# ---------------------------------------------------------------------------

_KR_FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "korean_law")


def _kr_fixture(name):
    with open(os.path.join(_KR_FIXTURES, name), encoding="utf-8") as f:
        return f.read()


_KR_LAW = _kr_fixture("law_articles_labor_standards.txt")
_KR_CASE = _kr_fixture("get_decision_text_2026da202771.txt")
_KR_LAW_TITLE = "근로기준법 제23조 해고 등의 제한"
_KR_CASE_TITLE = "손해배상(기) (2026다202771)"

_KR_ANSWER = (
    "「근로기준법」 제23조제1항은 사용자는 근로자에게 정당한 이유 없이 해고, 휴직, 정직, 전직, 감봉, 그 밖의 징벌을 하지 못한다고 정합니다. "
    "대법원 2026다202771, 2026. 8. 13. 선고 판결은 가집행선고 없이 지급한 돈은 임의 변제로 본다고 판단했습니다. "
    "따라서 귀하는 노동위원회에 구제신청을 고려해 보실 수 있습니다."
)


def _fake_labeller(labels, calls=None):
    def label(system, user):
        if calls is not None:
            calls.append((system, user))
        return json.dumps({"labels": labels})
    return label


class KoreanSentenceSplitTests(unittest.TestCase):
    def test_korean_paragraph_splits_into_sentences(self):
        text = "사용자는 정당한 이유 없이 해고하지 못합니다. 따라서 해고는 무효입니다! 구제신청이 가능합니까? 「근로기준법」을 보십시오."
        self.assertEqual(confidence.korean_sentences(text), [
            "사용자는 정당한 이유 없이 해고하지 못합니다.",
            "따라서 해고는 무효입니다!",
            "구제신청이 가능합니까?",
            "「근로기준법」을 보십시오.",
        ])

    def test_dates_and_case_numbers_stay_whole(self):
        text = "대법원 1965. 8. 31. 선고 65다1311, 1312 판결이 있습니다. 이 판결은 1965.8.31.에 나왔습니다."
        self.assertEqual(confidence.korean_sentences(text), [
            "대법원 1965. 8. 31. 선고 65다1311, 1312 판결이 있습니다.",
            "이 판결은 1965.8.31.에 나왔습니다.",
        ])

    def test_provision_numbers_do_not_end_a_sentence(self):
        text = "관련 조문은 근로기준법 제23조. 제24조도 함께 보십시오."
        self.assertEqual(len(confidence.korean_sentences(text)), 1)

    def test_english_splitter_left_the_whole_paragraph_as_one(self):
        # The bug this fixes: the English splitter never splits before Hangul.
        self.assertNotEqual(len(confidence._candidate_sentences(_KR_ANSWER)), 3)
        self.assertEqual(len(confidence.kr_candidate_sentences(_KR_ANSWER)), 3)

    def test_markdown_is_cleaned_like_the_rendered_answer(self):
        out = confidence.kr_candidate_sentences("## 결론\n- **해고는 무효**입니다. 구제신청이 가능합니다.")
        self.assertEqual(out, ["결론", "해고는 무효입니다.", "구제신청이 가능합니다."])


class KoreanVerbatimTests(unittest.TestCase):
    def test_bracketed_statute_quote_is_quoted_with_no_model_call(self):
        calls = []
        answer = (
            "「근로기준법」 제23조제1항은 “사용자는 근로자에게 정당한 이유 없이 해고, 휴직, 정직, 전직, 감봉, "
            "그 밖의 징벌(懲罰)(이하 \"부당해고등\"이라 한다)을 하지 못한다”라고 규정합니다.\n"
            "> 민사소송법 제215조 제2항에서 원상회복의 대상으로 규정하고 있는 ‘가집행의 선고에 따라 지급한 물건’이라 함은 가집행의 결과로서 피고가 원고에게 이행한 물건만을 의미한다."
        )
        sources = [confidence.KrSource(_KR_LAW_TITLE, _KR_LAW, "statute"),
                   confidence.KrSource(_KR_CASE_TITLE, _KR_CASE, "decision")]
        spans = confidence.korean_provenance_spans(answer, sources, _fake_labeller([], calls))
        self.assertEqual([s.tier for s in spans], ["QUOTED", "QUOTED"])
        self.assertEqual(spans[0].why, _KR_LAW_TITLE)
        self.assertEqual(spans[1].why, _KR_CASE_TITLE)
        self.assertEqual(spans[0].why_code, "quoted")
        self.assertEqual(calls, [])

    def test_corner_brackets_and_nfd_are_normalized(self):
        import unicodedata
        src = unicodedata.normalize("NFD", "근로기준법 제23조 사용자는 정당한 이유 없이 해고하지 못한다")
        self.assertTrue(confidence._is_verbatim_match("「근로기준법」 제23조 사용자는 정당한 이유 없이 해고하지 못한다", [src]))

    def test_hangul_quote_minimum_is_shorter_than_english(self):
        # 14 Hangul characters: under the English 20-character bar, over the Hangul one.
        self.assertTrue(confidence._is_verbatim_match("정당한 이유 없이 해고 못한다", ["사용자는 정당한 이유 없이 해고 못한다고 정한다"]))
        self.assertFalse(confidence._is_verbatim_match("short phrase here", ["a short phrase here indeed"]))


class KoreanLabellingTests(unittest.TestCase):
    def _sources(self):
        return [confidence.KrSource(_KR_LAW_TITLE, _KR_LAW, "statute"),
                confidence.KrSource(_KR_CASE_TITLE, _KR_CASE, "decision")]

    def test_model_labels_map_to_the_right_sentences(self):
        calls = []
        spans = confidence.korean_provenance_spans(_KR_ANSWER, self._sources(), _fake_labeller([
            {"i": 1, "label": "SOURCED", "source": 1},
            {"i": 2, "label": "SOURCED", "source": 2},
            {"i": 3, "label": "UNSOURCED", "source": None},
        ], calls))
        self.assertEqual(len(calls), 1)  # one call per turn
        self.assertEqual([s.tier for s in spans], ["SOURCED", "SOURCED", "UNSOURCED"])
        self.assertTrue(spans[0].quote.startswith("「근로기준법」 제23조제1항은"))
        self.assertEqual(spans[1].why, _KR_CASE_TITLE)
        self.assertEqual([s.why_code for s in spans], ["sourced", "sourced", "unsourced"])
        # Every quote is a verbatim slice of the answer, so it still matches in the app.
        for s in spans:
            self.assertIn(s.quote, _KR_ANSWER)

    def test_timeout_sends_no_payload(self):
        def boom(system, user):
            raise TimeoutError("labeller timed out")
        self.assertIsNone(confidence.korean_provenance_spans(_KR_ANSWER, self._sources(), boom))

    def test_bad_json_sends_no_payload(self):
        self.assertIsNone(confidence.korean_provenance_spans(_KR_ANSWER, self._sources(), lambda s, u: "SOURCED, SOURCED"))
        self.assertIsNone(confidence.korean_provenance_spans(_KR_ANSWER, self._sources(), lambda s, u: '{"labels": "x"}'))

    def test_no_labeller_sends_no_payload(self):
        self.assertIsNone(confidence.korean_provenance_spans(_KR_ANSWER, self._sources(), None))

    def test_a_skipped_sentence_gets_no_span(self):
        spans = confidence.korean_provenance_spans(_KR_ANSWER, self._sources(), _fake_labeller([
            {"i": 1, "label": "SOURCED", "source": 1},
            {"i": 3, "label": "UNSOURCED"},
            {"i": 9, "label": "SOURCED"},       # out of range: ignored
            {"i": 2, "label": "MAYBE"},         # unknown label: ignored
        ]))
        self.assertEqual([s.tier for s in spans], ["SOURCED", "UNSOURCED"])

    def test_source_budget_is_respected_and_authorities_go_first(self):
        sources = [confidence.KrSource("search", "검색 " * 20000, "other")] + self._sources()
        user, shown = confidence.build_kr_label_prompt(["문장."], sources)
        self.assertEqual(shown[:2], [1, 2])  # statute and decision before the search listing
        body = user.split("\nSENTENCES:")[0]
        self.assertLessEqual(len(body), confidence.KR_LABEL_SOURCE_BUDGET + 500)
        self.assertIn("정당한 이유 없이", body)


class KoreanCitationSpanTests(unittest.TestCase):
    def test_citations_by_name_get_stable_kr_keys(self):
        cites = confidence.find_kr_citations(_KR_ANSWER + " 민법 제750조와 서울고등법원 2019나2034567 판결.")
        self.assertEqual([c.key for c in cites], [
            "kr:law:근로기준법:제23조", "kr:case:2026다202771", "kr:law:민법:제750조", "kr:case:2019나2034567",
        ])
        self.assertEqual(cites[0].label, "「근로기준법」 제23조제1항")
        self.assertEqual(cites[1].label, "대법원 2026다202771")

    def test_dates_and_counts_are_not_case_numbers(self):
        self.assertEqual(confidence.find_kr_citations("2023년3월부터 3개월 동안 10일마다"), [])

    def test_only_retrieved_authorities_become_citation_spans(self):
        pool = [{"title": _KR_LAW_TITLE, "text": _KR_LAW},
                {"title": _KR_CASE_TITLE, "text": _KR_CASE}]
        spans = confidence.kr_citation_spans(_KR_ANSWER + " 민법 제750조도 참고하십시오.", pool)
        self.assertEqual([(s.ref, s.tier, s.source) for s in spans], [
            ("kr:law:근로기준법:제23조", "QUOTED", "citation"),
            ("kr:case:2026다202771", "QUOTED", "citation"),
        ])  # 민법 제750조 was never retrieved: no span

    def test_citation_text_stays_in_the_sentence_quote(self):
        # ilovelawyer-api removes it from the quote only once it really links the citation, so an
        # unlinked citation still matches as plain prose.
        self.assertIn("「근로기준법」 제23조제1항", confidence.kr_candidate_sentences(_KR_ANSWER)[0])


class KoreanPayloadTests(unittest.TestCase):
    def _state(self, labels):
        st = SimpleNamespace(
            last_search_legal_results=[{"title": _KR_LAW_TITLE, "text": _KR_LAW},
                                       {"title": _KR_CASE_TITLE, "text": _KR_CASE}],
            case_documents=None, prompt=[], openai_client=object())
        return st

    def test_stored_kr_turn_end_to_end(self):
        st = self._state(None)
        labeller = _fake_labeller([{"i": 1, "label": "SOURCED", "source": 1},
                                   {"i": 2, "label": "SOURCED", "source": 2},
                                   {"i": 3, "label": "UNSOURCED"}])
        with patch.object(srv, "exhibit_texts", return_value=[]), \
                patch.object(srv, "_kr_confidence_labeller", return_value=labeller), \
                patch.dict(os.environ, {"LEGAL_CHAT_MODEL_KR": "kr-model", "LEGAL_CHAT_MODEL_PH": "ph-model"}):
            payload = srv._build_kr_confidence_payload(_KR_ANSWER, st)
        self.assertEqual(payload["persona"], "legal_kr")
        self.assertEqual(payload["model"], "kr-model")  # not the PH env var any more
        tiers = [(s["source"], s["tier"]) for s in payload["spans"]]
        self.assertEqual(tiers[:2], [("citation", "QUOTED"), ("citation", "QUOTED")])
        self.assertEqual([t for src, t in tiers if src == "provenance"], ["SOURCED", "SOURCED", "UNSOURCED"])
        json.loads(confidence.to_frame(payload))

    def test_kr_sources_keep_titles_and_kinds(self):
        with patch.object(srv, "exhibit_texts", return_value=["계약서 본문입니다."]):
            sources = srv._confidence_sources_kr(self._state(None))
        self.assertEqual([s.kind for s in sources], ["statute", "decision", "other"])
        self.assertIn("\n", sources[0].text)  # raw text, line structure kept for the prompt

    def test_labeller_failure_means_no_payload(self):
        with patch.object(srv, "exhibit_texts", return_value=[]), \
                patch.object(srv, "_kr_confidence_labeller", return_value=lambda s, u: "not json"):
            self.assertIsNone(srv._build_kr_confidence_payload(_KR_ANSWER, self._state(None)))

    def test_labeller_uses_luna_low_effort_by_default(self):
        seen = {}

        def fake_create(client, **args):
            seen.update(args)
            return SimpleNamespace(output_text='{"labels": []}')

        st = self._state(None)
        with patch.object(srv.legal_responses_chain, "create_response", side_effect=fake_create), \
                patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CONFIDENCE_KR_MODEL", None)
            srv._kr_confidence_labeller(st)("sys", "user")
        self.assertEqual(seen["model"], "gpt-5.6-luna")
        self.assertEqual(seen["reasoning"], {"effort": "low"})

    def test_ph_and_uk_spans_have_no_why_code(self):
        spans = confidence.provenance_spans("The employer must give a reason for dismissal.", ["employer reason dismissal"])
        self.assertNotIn("why_code", spans[0].to_dict())


if __name__ == "__main__":
    unittest.main()
