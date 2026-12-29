"""Korean step labels in the chat's progress line, and the self-check summary in Korean."""

import unittest

import legal_verify
import trace_locale


class StepLabelTests(unittest.TestCase):
    def test_korean_reader_gets_korean_labels(self):
        self.assertEqual(trace_locale.step_label("Running get case document", "ko"), "사건 문서 읽는 중")
        self.assertEqual(trace_locale.step_label("Reading law text: 제3조", "ko"), "법령 본문 읽는 중: 제3조")
        self.assertEqual(trace_locale.step_label("Korean Law Search: 주택임대차보호법", "ko"), "한국 법령 검색: 주택임대차보호법")
        self.assertEqual(trace_locale.step_label("Reading law text", "ko"), "법령 본문 읽는 중")
        self.assertEqual(trace_locale.step_label("Running some new tool", "ko"), "도구 실행 중: some new tool")
        self.assertEqual(trace_locale.step_label("Reading document", "ko"), "문서 읽는 중")
        self.assertEqual(trace_locale.step_label("Reading: 임대차계약서.pdf", "ko"), "읽는 중: 임대차계약서.pdf")

    def test_other_readers_keep_the_english_label(self):
        for language in (None, "en", "tl"):
            self.assertEqual(trace_locale.step_label("Running get case document", language), "Running get case document")

    def test_self_check_label_in_korean(self):
        report = legal_verify.AuditReport(contradiction_resolutions=0, min_contradiction_resolutions=6)
        feedback = legal_verify.VerifierFeedback(message="m", summary=report.summary(), summary_ko=report.summary("ko"))
        self.assertEqual(legal_verify.self_check_label(feedback, "ko"), "자체 점검: 수정 중 (모순 6건 중 0건만 해소)")
        self.assertEqual(legal_verify.self_check_label(feedback, None), "Self-check: revising only 0/6 contradictions resolved")


if __name__ == "__main__":
    unittest.main()
