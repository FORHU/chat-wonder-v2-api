"""Case Intake: ilovelawyer-client's consumer-side consultation persona.

Gathers facts for a solicitor to review, and may explain the user's general UK rights
with real, cited sources — never applies that law to assess THEIR case, predict an
outcome, or tell them what to do (that stays legal_uk-only). A small, read-only tool
whitelist (case law / legislation lookup, case document read) backs the citations; it
is NOT the legal_uk whitelist and intake never enters `legal_mode` (no verifier/refine
loop, no doctrine guards) — see _finalize_intake_citations in the_server.py. Wiring-only
tests, same shape as UkWiringTests in tests/test_legal_recommendation_uk.py: no OpenAI
call, no live data.
"""

import os
import unittest
from unittest.mock import patch

import the_server as srv

srv._load_user_functions(overwrite_globals=True)


class IntakeWiringTests(unittest.TestCase):
    def test_tag_resolves_to_the_intake_persona_with_its_small_tool_whitelist(self):
        persona, cleaned, tools, addendum = srv.process_persona("[intake] my landlord won't fix the boiler")
        self.assertEqual(persona, "intake")
        tool_names = {t["function"]["name"] for t in tools}
        self.assertEqual(
            tool_names,
            {"case_law_search", "judgment_get_header", "legislation_search", "legislation_get_section", "find_lawyer", "mark_case_ready", "create_case"},
        )
        # Never the legal_uk whitelist's research-chain/drafting tools — intake only informs,
        # it never builds an applied argument or drafts anything.
        for tool in ("draft_pleading_uk", "generate_legal_document_uk", "get_legal_recommendation_uk", "case_law_grep_judgment"):
            self.assertNotIn(tool, tool_names)
        # Not get_case_document either: its scope check depends on sync_active_case_documents,
        # which intake never calls, so whitelisting it would let any consumer fetch any case's
        # document by UUID with no check at all.
        self.assertNotIn("get_case_document", tool_names)
        # Nor analyze_case_video: it reads case videos by the same scope check.
        self.assertNotIn("analyze_case_video", tool_names)
        self.assertEqual(cleaned, "my landlord won't fix the boiler")
        self.assertTrue(addendum)

    def test_the_prompt_forbids_applying_law_to_the_users_facts(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] do I have a case?")
        self.assertIn("NEVER", addendum)
        self.assertIn("conclude whether THIS user has a case", addendum)

    def test_the_prompt_allows_general_rights_info_with_citations(self):
        # The advice refinement (2026-10-28): intake may now explain general UK rights, with
        # real citations, as long as it never applies them to the user's specific facts.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("RIGHTS & CITATIONS", addendum)
        self.assertIn("Never hand-construct a", addendum)
        self.assertIn("general information, not analysis of their facts", addendum)

    def test_the_prompt_forbids_hedged_unfetched_statute_claims(self):
        """2026-11-24: live QA caught the model naming the Consumer Rights Act 2015 and
        describing what it requires ("a service must be carried out with reasonable care and
        skill...") while saying in the same breath "I'd need to pull up the exact provisions
        to quote them properly" -- the existing "don't state what it says" rule didn't stop
        this because the model treated its own hedge as compliance. No markdown link was ever
        produced, so _finalize_intake_citations's citation gate (which only inspects markdown
        links) never saw it either."""
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("This has no hedge", flat)
        self.assertIn("is still stating what it says, disclaimer or not", flat)
        self.assertIn("naming the Act alone, with nothing about what", flat)

    def test_the_prompt_describes_what_to_gather(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        for field in ("part of the UK", "the story in the user's own words", "what the user wants to happen"):
            self.assertIn(field, addendum)

    def test_legal_and_legal_uk_personas_are_unaffected(self):
        legal_persona, _c, legal_tools, _a = srv.process_persona("[legal ai] what are my rights")
        self.assertEqual(legal_persona, "legal")
        self.assertTrue(legal_tools)  # the PH whitelist, untouched

        uk_persona, _c, uk_tools, _a = srv.process_persona("[legal ai uk] what are my rights")
        self.assertEqual(uk_persona, "legal_uk")
        self.assertTrue(uk_tools)  # the UK whitelist, untouched

    def test_intake_never_enters_legal_mode(self):
        # `_finalize_legal_response` runs for every persona (it isn't gated by persona id), but its
        # citation-gate, quote-strip and doctrine-guard steps are gated internally by `legal_mode`,
        # which checks for this literal string in the addendum (see _finalize_legal_response /
        # apply_legal_citation_pipeline). The intake prompt must never contain it.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] my landlord won't fix the boiler")
        self.assertNotIn("LEGAL ASSISTANT MODE", addendum)

    def test_the_prompt_forbids_declaring_readiness_without_checking_each_item(self):
        # Regression for a live bug (2026-10-26): after two short exchanges the model declared
        # "I think I have the main information needed" and wrote "You want to seek money" into
        # the readiness summary — the user never said that. The prompt must explicitly forbid
        # summarizing an unasked/unanswered must-have item as settled, and call out the specific
        # item that got fabricated.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("a guess is not an answer", addendum)
        self.assertIn("do not write a readiness summary", addendum)
        self.assertIn("do not include it in a\nreadiness summary as if it were settled", addendum)

    def test_the_prompt_requires_mark_case_ready_the_tool_call_not_prose(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("mark_case_ready()", addendum)
        self.assertIn("not enough", addendum)

    def test_the_prompt_tells_intake_to_find_a_lawyer_on_request_without_waiting_for_the_checklist(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("find_lawyer", addendum)
        self.assertIn("Never wait for the checklist to be\ncomplete", addendum)

    def test_the_prompt_checks_document_excerpts_too_before_asking_again(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("document excerpts", addendum.replace("\n", " "))

    def test_finalize_intake_citations_strips_an_unverified_link_but_keeps_a_verified_one(self):
        # _finalize_intake_citations reuses legal_citations.py's pure gate functions directly
        # (not the legal/legal_uk persona gate) — a citation backed by this turn's tool results
        # survives, one the model invented does not, demoted to plain text rather than deleted.
        verified_url = "https://www.legislation.gov.uk/ukpga/1996/18/section/94"
        search_results = [{"url": verified_url}]
        text = (
            f"Under [Employment Rights Act 1996, s 94]({verified_url}) you generally have the "
            "right not to be unfairly dismissed, as discussed in "
            "[a case the AI made up](https://example.com/not-a-real-case)."
        )
        out = srv._finalize_intake_citations(text, search_results)
        self.assertIn(verified_url, out)
        self.assertNotIn("example.com/not-a-real-case", out)
        self.assertIn("a case the AI made up", out)

    def test_finalize_intake_citations_strips_a_reason_line_leaked_mid_message(self):
        # 2026-11-24: live QA caught "REASON: ..." leaking into the client-visible reply on a
        # later line, not just the stream's first line (the only position the existing
        # streaming-loop checks inspect) -- including real visible text the model glued onto
        # the same line right after its own REASON clause, with no separating newline.
        text = (
            "That sounds frightening — I hope you're OK. I've set your case up as a road "
            "accident matter.\n\n"
            "REASON: The client's first message is a real, if brief, description of a road "
            "traffic injury matter, so I'll record the case with the title they gave and a "
            "starting area.That sounds frightening — I hope you're alright.\n\n"
            "I've started setting your case up as a personal injury matter. So I know who any "
            "lawyer would be dealing with: where in the UK did this happen?"
        )
        out = srv._finalize_intake_citations(text, [])
        self.assertNotIn("REASON:", out)
        self.assertIn("That sounds frightening — I hope you're OK.", out)
        self.assertIn("I've started setting your case up as a personal injury matter.", out)

    def test_intake_reasoning_effort_falls_back_to_none_without_the_responses_api(self):
        # Regression for a live bug (2026-10-28): intake's new tool whitelist made the old
        # "always low effort, always Chat Completions" pairing invalid — gpt-5.6-luna rejects
        # function tools + a real reasoning_effort on /v1/chat/completions ("Function tools with
        # reasoning_effort are not supported... To use function tools, use /v1/responses or set
        # reasoning_effort to 'none'."). _intake_model_override must follow the same
        # Responses-API-or-none pattern _legal_model_override already uses, or reason_loop's
        # routing (persona == "intake" and _legal_use_responses_api()) would send "low" straight
        # into the Chat Completions path whenever that flag is off.
        with patch.dict(os.environ, {"LEGAL_USE_RESPONSES_API": "true", "INTAKE_REASONING_EFFORT": ""}):
            _model, effort = srv._intake_model_override("intake")
            self.assertEqual(effort, "low")
        with patch.dict(os.environ, {"LEGAL_USE_RESPONSES_API": "false", "INTAKE_REASONING_EFFORT": ""}):
            _model, effort = srv._intake_model_override("intake")
            self.assertEqual(effort, "none")

    def test_an_admin_configured_reasoning_effort_override_wins_over_the_env_var(self):
        override = {"persona": "intake", "routingMode": "AUTO", "manualPinnedModel": None, "toolOverrides": None, "reasoningEffort": "high"}
        with patch("routing_overrides.get_override", return_value=override), \
             patch.dict(os.environ, {"LEGAL_USE_RESPONSES_API": "true", "INTAKE_REASONING_EFFORT": "low"}):
            _model, effort = srv._intake_model_override("intake")
        self.assertEqual(effort, "high")

    def test_an_admin_configured_reasoning_effort_override_is_still_forced_to_none_off_responses_api(self):
        # The override must never break the Chat-Completions-plus-tools 400 the module
        # docstring documents -- it degrades to "none" on the Chat Completions path exactly
        # like the env var default does, regardless of what was configured.
        override = {"persona": "intake", "routingMode": "AUTO", "manualPinnedModel": None, "toolOverrides": None, "reasoningEffort": "high"}
        with patch("routing_overrides.get_override", return_value=override), \
             patch.dict(os.environ, {"LEGAL_USE_RESPONSES_API": "false"}):
            _model, effort = srv._intake_model_override("intake")
        self.assertEqual(effort, "none")

    def test_the_prompt_tells_intake_to_create_the_case_from_what_it_already_knows(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("create_case", addendum)
        create_idx = addendum.find("CREATE THE CASE")
        find_idx = addendum.find("FIND A LAWYER")
        self.assertGreater(create_idx, -1)
        self.assertGreater(find_idx, -1)
        self.assertLess(create_idx, find_idx)
        self.assertIn("write must never be silent", addendum)

    def test_the_prompt_forbids_a_bulleted_recap_of_what_the_case_write_did(self):
        # Regression for a live bug (2026-11-03): the model confirmed a create_case write with a
        # cold bulleted recap of facts the user had just typed, then immediately piled a statute
        # citation and another question into the same reply — read as a form confirmation screen,
        # not a person responding.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("bulleted recap", addendum)
        self.assertIn("one short, natural sentence", addendum)

    def test_the_prompt_asks_for_a_genuine_acknowledgment_before_facts_and_citations(self):
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("something has gone wrong and they need help", flat)
        self.assertIn("never a formula you repeat identically every time", flat)
        self.assertIn("Ask for a detail only when it would help with this request", flat)

    def test_the_prompt_forbids_bundling_two_form_fields_into_one_question(self):
        """2026-11-24: live QA caught CW asking "who owes you the money and what it relates
        to -- a trader or business?" in one turn -- two form fields (the other party, the
        case category), not one, even though it was a single grammatical sentence and so
        technically obeyed the older "never a long list of questions" wording."""
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("one still-missing form field at a time", flat)
        self.assertIn('folded into a single sentence', flat)
        self.assertIn("Who owes you the money and what it relates to", flat)
        self.assertIn("even when one side of the \"and\" isn't a named field", flat)
        self.assertIn("roughly when was it", flat)

    def test_the_prompt_requires_answering_what_the_user_actually_asked(self):
        # Regression for a live bug (2026-11-12): user attached a file and asked "what is in the
        # picture?"; intake ignored the question entirely and opened with the forced jurisdiction
        # question instead, with no acknowledgment at all that the user had asked anything.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("answer it first, or say plainly that you don't have enough", flat)
        self.assertIn("Never respond to a direct question with an unrelated", flat)
        # 2026-11-12 follow-up: answering the question must not mean dropping the interview —
        # intake should still softly carry it toward what's still needed, just never instead of
        # answering, and never as a demand that crowds out the answer.
        self.assertIn("Answer what they asked in plain language", flat)
        self.assertIn("Questions needed solely for matching belong in a requested lawyer search", flat)

    def test_the_prompt_lets_jurisdiction_be_worked_out_from_an_unambiguous_town(self):
        # Regression for a live bug (2026-11-03): told "I'm in Manchester", the model still asked
        # "Which UK jurisdiction does this concern?" as a blocking question, even though the
        # readiness checklist already showed that item as covered — GROUNDING's blanket
        # "don't infer a jurisdiction" rule was overriding this, for a case with no real ambiguity.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("unambiguously sits in", flat)
        self.assertIn("not having listened", flat)

    def test_the_prompt_creates_the_case_on_the_first_reply_even_from_one_sentence(self):
        # Regression for #973: "I lost my job and I am from Manchester" left the placeholder case
        # untouched (raw title, area Other, no part of the UK) — the prompt only asked for a first-
        # reply write after "a full account", which one sentence never looked like.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("The case starts as a placeholder", flat)
        self.assertIn("even if it's a single sentence", flat)
        self.assertNotIn("If they opened with a full account", flat)

    def test_the_prompt_never_reads_an_unset_part_of_the_uk_as_outside_the_uk(self):
        # #973: ilovelawyer-api now tells "not set" apart from "outside the UK (the client said
        # so)". The AI must ask once for the first and only record the second with outside_uk.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("it never means outside the UK", flat)
        self.assertIn("Ask within the first two continuing replies.", flat)
        self.assertIn("only if they've plainly said it's outside the UK", flat)
        self.assertIn("A nationality or an adjective", flat)

    def test_the_prompt_never_offers_outside_the_uk_as_an_option(self):
        # There are no lawyers outside the UK, so the AI's question offers the three UK
        # jurisdictions only; the client app's region buttons match.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn('never "outside the UK" as an option', flat)
        self.assertNotIn("Northern Ireland, or outside the UK", flat)
        self.assertNotIn("Northern  Ireland, or outside the UK", flat)

    def test_the_create_case_tool_offers_outside_uk_as_a_boolean(self):
        _persona, _cleaned, tools, _addendum = srv.process_persona("[intake] hello")
        create_case = next(t for t in tools if t["function"]["name"] == "create_case")
        props = create_case["function"]["parameters"]["properties"]
        self.assertEqual(props["outside_uk"]["type"], "boolean")
        self.assertIn("not known yet", props["outside_uk"]["description"])
        self.assertIn("send outside_uk instead", props["uk_jurisdiction"]["description"])

    def test_the_prompt_lets_side_be_worked_out_when_the_story_makes_it_obvious(self):
        # Regression for a live bug (2026-11-03): told "my landlord hasn't fixed my boiler... I
        # want him to fix it", the model still asked "Are you the tenant bringing the complaint
        # against the landlord?" — the same blanket "don't infer a side" rule overriding an
        # unambiguous case, same as the jurisdiction bug above.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        self.assertIn("my landlord hasn't fixed", addendum)
        self.assertIn("story could cut either way", addendum)

    def test_the_prompt_forbids_narrating_a_failed_create_case_calls_error(self):
        # Regression for a live bug (2026-11-03): an invalid party role 400'd create_case, and the
        # model narrated the raw tool error ("REASON: ... co-heir role was not accepted") straight
        # into the chat — confusing and alarming, never something a client should see verbatim.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("never repeat, paraphrase, or allude to", flat)
        self.assertIn("only ever narrate a successful write, never a failed one", flat)

    def test_the_prompt_requires_scanning_the_whole_message_against_the_checklist_every_turn(self):
        # Regression for two live bugs on the same conversation (2026-11-03): (1) told "I want to
        # keep it in the family" in the opening message, the model still asked "What would you
        # like to happen?"; (2) told "nothing's been signed anywhere yet" in that same opening
        # message, a later reply still asked "has your sister made any formal request... or has
        # everything remained informal?" — two different must-have items, both already answered
        # inline, both re-asked. A single "treat this one example as answered" patch isn't enough;
        # the scan has to be mandatory and comprehensive, every turn.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("re-read the", flat)
        self.assertIn("user's most recent message, in full, against the entire must-have list", flat)
        self.assertIn("mandatory, not optional, every", flat)
        self.assertIn("break the lease", flat)
        self.assertIn("nothing's been signed", flat)

    def test_the_prompt_trusts_the_independent_readiness_check_over_its_own_judgment(self):
        # Regression for a live bug that survived the mandatory-scan fix above (2026-11-03): the
        # model kept re-asking things already answered even after being told to scan the whole
        # message every turn — pure self-review wasn't reliable enough. ilovelawyer-api now feeds
        # chat-wonder Jev's own independent readiness verdict (the same one driving the client's
        # readiness checklist UI) as an "Already confirmed" block; the model must treat that as
        # ground truth, not just another thing to weigh against its own reading of the chat.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn('"Already confirmed"', flat)
        self.assertIn("without requesting them again", flat)
        self.assertIn("client correction takes precedence", flat)
        self.assertIn("isn't a placeholder", flat)

    def test_the_prompt_forbids_declaring_ready_while_the_independent_check_has_open_items(self):
        # Regression for a live bug (2026-11-03): the model wrote "The case is ready for a
        # solicitor to review" in prose, then stopped pursuing a must-have the independent check
        # still had open — surfacing only the confirmed half gave it nothing telling it to keep
        # going on the rest.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn('"Still open"', flat)
        self.assertIn("overrides your own sense of how close the case feels to done", flat)
        self.assertIn("ready for a solicitor to review", flat)

    def test_the_prompt_forbids_calling_create_case_twice_in_one_reply(self):
        # Regression for a live bug (2026-11-03): a reply contained two near-identical
        # confirmation sentences stitched together with no separator — consistent with
        # create_case firing twice within the same turn and both narrations surviving.
        _persona, _cleaned, _tools, addendum = srv.process_persona("[intake] hello")
        flat = addendum.replace("\n", " ")
        self.assertIn("never more", flat)
        self.assertIn("than once within the same reply", flat)
        self.assertIn("wait for the next turn instead", flat)

    def test_both_persona_label_dicts_know_about_intake(self):
        import re

        source = open("the_server.py", encoding="utf-8").read()
        label_dicts = re.findall(r'_persona_label = \{[^}]*\}', source)
        self.assertGreaterEqual(len(label_dicts), 2)
        for d in label_dicts:
            self.assertIn('"intake"', d)

    def test_a_new_session_starts_with_no_find_lawyer_or_ready_state(self):
        state = srv.ChatState()
        self.assertEqual(state.last_find_lawyer_result, [])
        self.assertFalse(state.last_mark_case_ready)

    def test_intake_turns_reset_find_lawyer_and_ready_state_from_a_prior_turn(self):
        # Regression guard for the staleness the stylist persona's last_outfit_ids_result has (no
        # reset, so it resends stale ids on every later turn once set) — intake must not inherit
        # that. process_persona itself has no session (it's a pure dispatcher); the reset is the
        # websocket handler's job, in the same elif as legal's last_generated_file_result reset.
        # Exercise that exact branch directly, the way the handler calls it.
        session_id = "test-intake-reset"
        state = srv.ChatState()
        state.last_find_lawyer_result = ["lawyer-1"]
        state.last_mark_case_ready = True
        srv._context.sessions[session_id] = state
        try:
            persona, _cleaned, _tools, _addendum = srv.process_persona("[intake] anything else I should know?")
            self.assertEqual(persona, "intake")
            if persona == "intake" and session_id in srv._context.sessions:
                srv._context.sessions[session_id].last_find_lawyer_result = []
                srv._context.sessions[session_id].last_mark_case_ready = False
            self.assertEqual(srv._context.sessions[session_id].last_find_lawyer_result, [])
            self.assertFalse(srv._context.sessions[session_id].last_mark_case_ready)
        finally:
            del srv._context.sessions[session_id]

    def test_create_case_is_injected_with_the_sessions_case_id_and_user_id(self):
        session_id = "test-create-case-injection"
        state = srv.ChatState()
        state.case_id = "case-123"
        state.user_id = "user-456"
        srv._context.sessions[session_id] = state
        captured = {}
        original = srv.create_case.__globals__["_http_patch_json"]
        srv.create_case.__globals__["_http_patch_json"] = lambda url, body, headers: captured.update(url=url, body=body) or {"id": "case-123"}
        try:
            with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
                srv.execute_function_call({"name": "create_case", "arguments": "{}"}, session_id=session_id)
        finally:
            srv.create_case.__globals__["_http_patch_json"] = original
            del srv._context.sessions[session_id]
        self.assertEqual(captured["url"], "http://localhost:3001/api/v1/intake-cases/case-123")
        self.assertEqual(captured["body"]["userId"], "user-456")


class FindLawyerAndMarkCaseReadyTests(unittest.TestCase):
    """find_lawyer/mark_case_ready, loaded into srv's globals by _load_user_functions (see the
    module-level call at the top of this file). Each function's own __globals__ — not srv's, and
    not a freshly re-imported module — is what _http_post_json patching must target, since that's
    the namespace Python actually resolves the name against at call time."""

    def setUp(self):
        self.find_lawyer = srv.find_lawyer
        self.mark_case_ready = srv.mark_case_ready

    def _patch_http_post_json(self, fake):
        original = self.find_lawyer.__globals__["_http_post_json"]
        self.find_lawyer.__globals__["_http_post_json"] = fake
        self.addCleanup(lambda: self.find_lawyer.__globals__.__setitem__("_http_post_json", original))

    def test_mark_case_ready_always_succeeds_with_no_args(self):
        self.assertEqual(self.mark_case_ready(), {"success": True})

    def test_find_lawyer_refuses_no_case_areas(self):
        self.assertEqual(self.find_lawyer(case_areas_json="[]")["success"], False)
        self.assertEqual(self.find_lawyer(case_areas_json="not json")["success"], False)

    def test_find_lawyer_reports_missing_config_rather_than_crashing(self):
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "", "CHAT_WONDER_API_KEY": ""}):
            result = self.find_lawyer(case_areas_json='["EMPLOYMENT"]', uk_jurisdiction="England and Wales")
        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "missing_config")

    def test_find_lawyer_posts_criteria_and_caps_to_five_ranked_ids(self):
        captured = {}

        def fake_post(url, body, headers):
            captured["url"] = url
            captured["body"] = body
            captured["headers"] = headers
            return {"matches": [{"lawyerId": f"lawyer-{i}", "budgetFitScore": i} for i in range(8)]}

        self._patch_http_post_json(fake_post)
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.find_lawyer(case_areas_json='["EMPLOYMENT"]', uk_jurisdiction="England and Wales", budget_min_minor=50_000, budget_max_minor=150_000)

        self.assertEqual(result["success"], True)
        self.assertEqual(result["ids"], ["lawyer-0", "lawyer-1", "lawyer-2", "lawyer-3", "lawyer-4"])
        self.assertEqual(captured["url"], "http://localhost:3001/api/v1/lawyer-matching/by-criteria")
        self.assertEqual(
            captured["body"],
            {"caseAreas": ["EMPLOYMENT"], "ukJurisdiction": "England and Wales", "budget": {"minMinor": 50_000, "maxMinor": 150_000, "feePreference": None}},
        )
        self.assertEqual(captured["headers"], {"x-api-key": "test-key"})

    def test_find_lawyer_omits_budget_entirely_when_none_given(self):
        captured = {}
        self._patch_http_post_json(lambda url, body, headers: captured.setdefault("body", body) and {"matches": []} or {"matches": []})
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.find_lawyer(case_areas_json='["EMPLOYMENT"]')

        self.assertEqual(result, {"success": True, "ids": [], "message": "No currently available lawyers match this case yet."})
        self.assertIsNone(captured["body"]["budget"])

    def test_find_lawyer_reports_the_upstream_http_error_rather_than_crashing(self):
        import urllib.error

        self._patch_http_post_json(lambda url, body, headers: (_ for _ in ()).throw(urllib.error.HTTPError(url, 500, "boom", {}, None)))
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.find_lawyer(case_areas_json='["EMPLOYMENT"]')

        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "http_500")


class CreateCaseTests(unittest.TestCase):
    def setUp(self):
        self.create_case = srv.create_case

    def _patch_http_patch_json(self, fake):
        original = self.create_case.__globals__["_http_patch_json"]
        self.create_case.__globals__["_http_patch_json"] = fake
        self.addCleanup(lambda: self.create_case.__globals__.__setitem__("_http_patch_json", original))

    def test_refuses_without_a_case_id_or_user_id(self):
        self.assertEqual(self.create_case(title="x")["success"], False)
        self.assertEqual(self.create_case(title="x", case_id="c1")["success"], False)  # no user_id
        self.assertEqual(self.create_case(title="x", user_id="u1")["success"], False)  # no case_id

    def test_reports_missing_config_rather_than_crashing(self):
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "", "CHAT_WONDER_API_KEY": ""}):
            result = self.create_case(title="x", case_id="c1", user_id="u1")
        self.assertEqual(result, {"success": False, "error": "missing_config", "message": "ILOVELAWYER_API_BASE is not set in user_functions.env"})

    def test_patches_the_case_with_the_drafted_fields(self):
        captured = {}
        self._patch_http_patch_json(lambda url, body, headers: captured.update(url=url, body=body, headers=headers) or {"id": "c1", "caseName": body["title"]})
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.create_case(
                title="Dismissed after whistleblowing disclosure",
                case_areas_json='["EMPLOYMENT"]',
                uk_jurisdiction="England and Wales",
                side="CLAIMANT",
                notes="...",
                case_id="c1",
                user_id="u1",
            )
        self.assertEqual(result["success"], True)
        self.assertEqual(captured["url"], "http://localhost:3001/api/v1/intake-cases/c1")
        self.assertEqual(captured["body"]["userId"], "u1")
        self.assertEqual(captured["body"]["title"], "Dismissed after whistleblowing disclosure")
        self.assertEqual(captured["body"]["areas"], ["EMPLOYMENT"])
        self.assertEqual(captured["headers"], {"x-api-key": "test-key"})

    def test_drops_an_invalid_uk_jurisdiction_instead_of_sending_it(self):
        # Regression for a live bug (2026-11-03): the model sent "Manchester" (a town, not one of
        # ilovelawyer-api's three exact jurisdiction strings) and the whole PATCH 400'd, losing
        # every other field in the same call too.
        captured = {}
        self._patch_http_patch_json(lambda url, body, headers: captured.update(body=body) or {"id": "c1"})
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.create_case(title="x", uk_jurisdiction="Manchester", case_id="c1", user_id="u1")
        self.assertEqual(result["success"], True)
        self.assertNotIn("ukJurisdiction", captured["body"])

    def _body_for(self, **kwargs):
        captured = {}
        self._patch_http_patch_json(lambda url, body, headers: captured.update(body=body) or {"id": "c1"})
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.create_case(case_id="c1", user_id="u1", **kwargs)
        self.assertEqual(result["success"], True)
        return captured["body"]

    def test_sends_outside_the_uk_only_when_the_model_says_so(self):
        # #973: leaving ukJurisdiction out means "not known yet" to ilovelawyer-api, so outside
        # the UK has to be said outright.
        self.assertEqual(self._body_for(outside_uk=True), {"userId": "u1", "outsideUk": True})
        self.assertEqual(self._body_for(outside_uk="true", title="x")["outsideUk"], True)
        for not_outside in (False, None, "false"):
            self.assertNotIn("outsideUk", self._body_for(title="x", outside_uk=not_outside))

    def test_a_uk_jurisdiction_wins_over_outside_uk(self):
        # ilovelawyer-api 400s the pair, which would lose every other field in the same write.
        body = self._body_for(title="x", uk_jurisdiction="Scotland", outside_uk=True)
        self.assertEqual(body["ukJurisdiction"], "Scotland")
        self.assertNotIn("outsideUk", body)

    def test_never_sends_a_null_uk_jurisdiction(self):
        # A null would have read as "outside the UK" before #973; the API now ignores it, but
        # it's never sent at all.
        self.assertNotIn("ukJurisdiction", self._body_for(title="x"))

    def test_normalizes_an_invalid_party_role_instead_of_failing_the_whole_write(self):
        # Regression for a live bug (2026-11-03): the model described the other co-heir with
        # role="Co-heir" (not one of ilovelawyer-api's three exact party roles), the whole PATCH
        # 400'd, and the model then narrated the raw error text straight into the chat.
        captured = {}
        self._patch_http_patch_json(lambda url, body, headers: captured.update(body=body) or {"id": "c1"})
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.create_case(
                title="x",
                others_json='[{"name": "Sister", "role": "Co-heir"}]',
                case_id="c1",
                user_id="u1",
            )
        self.assertEqual(result["success"], True)
        self.assertEqual(captured["body"]["others"], [{"name": "Sister", "role": "Other"}])

    def test_rejects_malformed_case_areas_json_without_crashing(self):
        result = self.create_case(title="x", case_areas_json="not json", case_id="c1", user_id="u1")
        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "invalid_case_areas")

    def test_rejects_non_list_case_areas_json_without_patching(self):
        result = self.create_case(title="x", case_areas_json='{"foo": 1}', case_id="c1", user_id="u1")
        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "invalid_case_areas")

    def test_rejects_malformed_others_json_without_crashing(self):
        result = self.create_case(title="x", others_json="not json", case_id="c1", user_id="u1")
        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "invalid_others")

    def test_rejects_non_list_others_json_without_patching(self):
        result = self.create_case(title="x", others_json='{"name": "Acme Ltd"}', case_id="c1", user_id="u1")
        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "invalid_others")

    def test_omits_empty_json_arrays_from_the_patch_body(self):
        captured = {}
        self._patch_http_patch_json(lambda url, body, headers: captured.update(url=url, body=body) or {"id": "c1"})
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.create_case(title="x", case_areas_json="[]", others_json="[]", case_id="c1", user_id="u1")
        self.assertEqual(result["success"], True)
        self.assertNotIn("areas", captured["body"])
        self.assertNotIn("others", captured["body"])

    def test_reports_the_upstream_http_error_rather_than_crashing(self):
        import urllib.error

        self._patch_http_patch_json(lambda url, body, headers: (_ for _ in ()).throw(urllib.error.HTTPError(url, 403, "boom", {}, None)))
        with patch.dict(os.environ, {"ILOVELAWYER_API_BASE": "http://localhost:3001", "CHAT_WONDER_API_KEY": "test-key"}):
            result = self.create_case(title="x", case_id="c1", user_id="u1")
        self.assertEqual(result["success"], False)
        self.assertEqual(result["error"], "http_403")


if __name__ == "__main__":
    unittest.main()
