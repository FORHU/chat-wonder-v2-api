# tests/test_intake_structured_state.py
"""#158: the [INTAKE_SUGGESTIONS] payload the websocket handler sends for INTAKE_PERSONAS turns.
Wiring-only tests against the pure helper functions, same mocking style as test_describe_image.py
-- no real OpenAI call, no live data.

#157's field/missing mapping used to live here too (as [INTAKE_STATE]) but was removed: it
duplicated ilovelawyer-api's existing ClientIntakeSvc extraction, which derives the same fields
from data it already has with no second LLM call. See the plan's reconciliation note."""
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import the_server as srv


def _fake_json_client(payload_json: str):
    def create(**kw):
        return NS(choices=[NS(message=NS(content=payload_json), finish_reason="stop")])
    return NS(chat=NS(completions=NS(create=create)))


class IntakeConversationTextTests(unittest.TestCase):
    def test_conversation_text_interleaves_client_and_assistant_turns(self):
        state = srv.ChatState()
        state.prompt = ["my landlord won't fix the boiler"]
        state.generated = ["Where are you based?"]
        text = srv._intake_conversation_text(state)
        self.assertIn("Client: my landlord won't fix the boiler", text)
        self.assertIn("Assistant: Where are you based?", text)


class RepeatedRegionTests(unittest.TestCase):
    def test_korean_workplace_from_replayed_story_replaces_picker(self):
        state = srv.ChatState()
        state.intake_client_messages = ["여수에서 일하다가 다쳤어요."]
        state.current_query = "사건 준비를 도와주세요."
        state.openai_client = _fake_json_client('{"town":"여수","quote":"여수에서 일하다가 다쳤어요.","nextQuestion":"언제 다치셨나요?"}')
        reply = "말씀 감사합니다. 어느 시/도에서 있었던 일인가요?"
        state.generated = [srv._finalize_intake_citations(reply, [], state)]
        self.assertEqual(state.generated[-1], "말씀 감사합니다. 언제 다치셨나요?")
        self.assertNotIn("서울특별시", srv._generate_intake_suggestions(state))

    def test_philippine_replacement_requires_client_evidence_about_the_delivery(self):
        state = srv.ChatState()
        state.generated = ["The delivery was in Cavite."]
        state.intake_client_messages = ["My supplier lives in Cavite."]
        state.openai_client = _fake_json_client('{"town":"Cavite","quote":"The delivery was in Cavite.","nextQuestion":"When did it arrive?"}')
        self.assertEqual(srv._finalize_intake_citations("Saang lungsod ang paghahatid?", [], state), "Saang lungsod ang paghahatid?")

    def test_changes_only_the_question_when_incident_place_is_sourced(self):
        state = srv.ChatState()
        state.current_query = "The van broke down in Cardiff."
        state.openai_client = _fake_json_client('{"town":"Cardiff","quote":"The van broke down in Cardiff.","nextQuestion":"When did the breakdown happen?"}')
        reply = "A dated receipt can help. Which part of the UK did this happen in?"
        self.assertEqual(srv._finalize_intake_citations(reply, [], state), "A dated receipt can help. When did the breakdown happen?")

    def test_unrelated_address_or_unsourced_location_keeps_the_question(self):
        state = srv.ChatState()
        state.current_query = "I live in Cardiff. The van broke down while I was travelling."
        reply = "Which part of the UK did this happen in?"
        for payload in ('{}', '{"town":"Cardiff","quote":"I broke down in Cardiff","nextQuestion":"When did it happen?"}'):
            state.openai_client = _fake_json_client(payload)
            self.assertEqual(srv._finalize_intake_citations(reply, [], state), reply)


class IntakeSideAndLanguageTests(unittest.TestCase):
    def test_potential_defendant_is_classified_from_the_original_account(self):
        state = srv.ChatState()
        state.intake_client_messages = ["The supplier is threatening to sue me."]
        state.current_query = "Can the invoices help?"
        state.openai_client = _fake_json_client('{"side":"RESPONDENT","quote":"The supplier is threatening to sue me."}')
        self.assertEqual(srv._intake_side(state), "RESPONDENT")
        self.assertEqual(srv._finalize_intake_citations("No complaint yet.\n- **Your position:** Claimant", [], state),
                         "No complaint yet.\n- **Your position:** Respondent")

    def test_role_from_assistant_only_is_not_a_case_fact(self):
        state = srv.ChatState()
        state.current_query = "I need to prepare."
        state.generated = ["You are bringing the claim."]
        state.openai_client = _fake_json_client('{"side":"CLAIMANT","quote":"You are bringing the claim."}')
        self.assertIsNone(srv._intake_side(state))
        self.assertEqual(srv._finalize_intake_citations("I saved the invoice.\nYour side: Claimant", [], state), "I saved the invoice.")

    def test_ending_review_preserves_source_names_and_intentional_translation(self):
        state = srv.ChatState()
        state.openai_client = _fake_json_client('{"unrelated":true}')
        state.current_query = "Can a receipt help?"
        self.assertEqual(srv._review_intake_reply_ending("Keep the receipt. 忽然", state), "Keep the receipt.")
        state.current_query = "The shop is 松山"
        self.assertEqual(srv._review_intake_reply_ending("The shop name is recorded. 松山", state), "The shop name is recorded. 松山")
        state.current_query = "How would you write that in Chinese?"
        state.openai_client = _fake_json_client('{}')
        self.assertEqual(srv._review_intake_reply_ending("In Chinese. 收據", state), "In Chinese. 收據")


class GenerateIntakeSuggestionsTests(unittest.TestCase):
    def test_returns_empty_list_when_the_assistant_has_not_spoken_yet(self):
        state = srv.ChatState()
        self.assertEqual(srv._generate_intake_suggestions(state), [])

    def test_delivery_timestamp_offers_a_reply_without_suggesting_another_question(self):
        state = srv.ChatState()
        state.prompt = ["The message says repayment depends on another tenant."]
        state.generated = ["What date and time does that message show?"]
        state.openai_client = _fake_json_client('{"suggestions":["Where could I check the date if the chat view does not show it?","6 November","I need to check the date"]}')
        self.assertEqual(srv._build_intake_suggestions_payload(state), {"suggestions": ["I need to check the date"]})

    def test_open_question_offers_help_without_suggesting_facts(self):
        state = srv.ChatState()
        state.prompt = ["I have the move-in inventory."]
        state.generated = ["What did the garden look like at handover?"]
        reply = "I need to check first"
        state.openai_client = _fake_json_client('{"suggestions":["It was overgrown","I need to check first","I need to check first"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), [reply])

    def test_returns_at_most_two_distinct_replies(self):
        state = srv.ChatState()
        state.prompt = ["my landlord won't fix the boiler"]
        state.generated = ["When did you first report it?"]
        payload = '{"suggestions": ["I need to check the date", "I only remember roughly when", "Leave this detail open for now"]}'
        state.openai_client = _fake_json_client(payload)
        suggestions = srv._generate_intake_suggestions(state)
        self.assertEqual(len(suggestions), 2)
        self.assertIn("I need to check the date", suggestions)

    def test_factual_choices_must_be_named_together_in_the_question(self):
        state = srv.ChatState()
        state.prompt = ["My employer got in touch."]
        state.generated = ["Was that by email or by phone?"]
        state.openai_client = _fake_json_client('{"options":["email","by phone"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), ["email", "by phone"])
        state.openai_client = _fake_json_client('{"options":["post","by phone"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), [])

    def test_unanswered_explicit_alternatives_and_duplicate_deferrals(self):
        state = srv.ChatState()
        state.prompt = ["My employer contacted me."]
        state.generated = ["Did they contact you by email or by phone?"]
        state.openai_client = _fake_json_client('{"options":[],"suggestions":[]}')
        self.assertEqual(srv._generate_intake_suggestions(state), ["by email", "by phone"])
        state.generated = ["What date does that message show?"]
        state.openai_client = _fake_json_client('{"suggestions":["I need to check first","I need to check the date"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), ["I need to check the date"])

    def test_numeric_choices_need_client_support_and_mentioned_items_are_not_a_menu(self):
        state = srv.ChatState()
        state.prompt = ["I have the letter."]
        state.generated = ["Was it 6 November or 9 November?"]
        state.openai_client = _fake_json_client('{"options":["6 November","9 November"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), [])
        state.prompt = ["One says 6 November, the other 9 November."]
        self.assertEqual(srv._generate_intake_suggestions(state), ["6 November", "9 November"])
        state.generated = ["How did email, phone affect the agreement?"]
        state.openai_client = _fake_json_client('{"options":["email","phone"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), [])

    def test_empty_suggestions_list_is_returned_as_is_not_an_error(self):
        state = srv.ChatState()
        state.prompt = ["hello"]
        state.generated = ["What's going on?"]
        state.openai_client = _fake_json_client('{"suggestions": []}')
        self.assertEqual(srv._generate_intake_suggestions(state), [])

    def test_returns_empty_list_on_openai_failure_rather_than_raising(self):
        state = srv.ChatState()
        state.prompt = ["hello"]
        state.generated = ["What's going on?"]

        def raise_err(**kw):
            raise RuntimeError("boom")

        state.openai_client = NS(chat=NS(completions=NS(create=raise_err)))
        self.assertEqual(srv._generate_intake_suggestions(state), [])

    def test_the_jurisdiction_question_always_gets_the_real_three_values_verbatim(self):
        """Live QA (2026-11-23) caught the model splitting "England and Wales" into two separate,
        invalid suggestions. This question's answer set is known in advance, so it's short-circuited
        before any OpenAI call is even made -- never trusted to a free-form rephrasing."""
        state = srv.ChatState()
        state.prompt = ["I was dismissed from my job."]
        state.generated = ["Which part of the UK did this happen in — England and Wales, Scotland, or Northern Ireland — and roughly where?"]

        def fail_if_called(**kw):
            raise AssertionError("should have short-circuited before calling OpenAI")

        state.openai_client = NS(chat=NS(completions=NS(create=fail_if_called)))
        self.assertEqual(srv._generate_intake_suggestions(state), ["England and Wales", "Scotland", "Northern Ireland"])

    def test_the_korean_place_question_always_gets_the_17_provinces_verbatim(self):
        """The Korean persona asks where in fixed words (intake_prompt_kr.txt), in Korean or
        English; the apps turn exactly this list into a picker that saves the case's place, so it
        is short-circuited like the UK question, never left to the model."""
        for question in (
            "알겠어요. 어느 시/도에서 있었던 일인가요?",
            "Thanks. Which city or province in Korea did this happen in?",
        ):
            state = srv.ChatState()
            state.prompt = ["사장님이 월급을 안 줘요"]
            state.generated = [question]

            def fail_if_called(**kw):
                raise AssertionError("should have short-circuited before calling OpenAI")

            state.openai_client = NS(chat=NS(completions=NS(create=fail_if_called)))
            suggestions = srv._generate_intake_suggestions(state)
            self.assertEqual(len(suggestions), 17)
            self.assertEqual(suggestions[0], "서울특별시")
            self.assertIn("경기도", suggestions)
            self.assertIn("제주특별자치도", suggestions)

    def test_the_korean_prompt_asks_the_place_question_in_the_recognised_words(self):
        """The marker and the prompt must stay in step: a reworded question loses the picker."""
        with open("resources/prompts/intake_prompt_kr.txt", encoding="utf-8") as f:
            prompt = f.read()
        for marker in srv._KR_PLACE_QUESTION_MARKERS:
            # The prompt wraps its lines, so a marker may span a line break.
            self.assertIn(marker, " ".join(prompt.split()))

    def test_closed_turn_and_previous_question_do_not_resurface_suggestions(self):
        state = srv.ChatState()
        state.generated = ["Which city or province in Korea did this happen in? We can stop here."]
        state.openai_client = _fake_json_client('{"suggestions":["Where could I check the date?"],"focus":"earlier question"}')
        self.assertEqual(srv._generate_intake_suggestions(state), [])

    def test_a_declarative_invitation_can_offer_help_with_the_named_gap(self):
        state = srv.ChatState()
        state.prompt = ["I have the handover inventory."]
        state.generated = ["A useful next detail is the date it was signed."]
        state.openai_client = _fake_json_client('{"focus":"the date it was signed","suggestions":["I need to check the date"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), ["I need to check the date"])

    def test_drops_the_interviewer_question_and_a_guessed_amount(self):
        state = srv.ChatState()
        state.prompt = ["My final wages never came."]
        state.generated = ["When were they due?"]
        state.openai_client = _fake_json_client('{"suggestions":["When were they due?","Was it 500?","Could I use a pay period?"]}')
        self.assertEqual(srv._generate_intake_suggestions(state), ["I need to check the date"])


class BuildIntakeSuggestionsPayloadTests(unittest.TestCase):
    def test_returns_none_when_the_assistant_has_not_spoken_yet(self):
        state = srv.ChatState()
        self.assertIsNone(srv._build_intake_suggestions_payload(state))

    def test_wraps_suggestions_in_the_payload_shape(self):
        state = srv.ChatState()
        state.prompt = ["my landlord won't fix the boiler"]
        state.generated = ["When did you first report it?"]
        state.openai_client = _fake_json_client('{"suggestions": ["I only remember roughly when"]}')
        payload = srv._build_intake_suggestions_payload(state)
        self.assertEqual(payload, {"suggestions": ["I only remember roughly when"]})

    def test_sends_an_explicit_empty_list_rather_than_none_when_nothing_is_confident(self):
        state = srv.ChatState()
        state.prompt = ["hello"]
        state.generated = ["What's going on?"]
        state.openai_client = _fake_json_client('{"suggestions": []}')
        payload = srv._build_intake_suggestions_payload(state)
        self.assertEqual(payload, {"suggestions": []})


if __name__ == "__main__":
    unittest.main()
