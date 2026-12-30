import unittest

from reason_filter import ReasonLineFilter


def run(chunks):
    f = ReasonLineFilter()
    out = "".join(f.feed(c) for c in chunks) + f.flush()
    return out, f.reason


class ReasonLineFilterTests(unittest.TestCase):
    def test_reason_on_a_later_line_is_dropped(self):
        # The PH dev leak (Dec 2026): a visible sentence, a line break, then the REASON note.
        out, reason = run(["I'll research the grounds first.\n", "REASON: To verify the ", "Civil Code."])
        self.assertEqual(out, "I'll research the grounds first.\n")
        self.assertEqual(reason, "To verify the Civil Code.")

    def test_mark_split_across_chunks(self):
        out, reason = run(["Answer.\nREA", "SON: internal", "\nMore text."])
        self.assertEqual(out, "Answer.\nMore text.")
        self.assertEqual(reason, "internal")

    def test_reason_after_text_on_the_same_line_keeps_the_text(self):
        out, _ = run(["Done. REASON: why\nNext line"])
        self.assertEqual(out, "Done. \nNext line")

    def test_text_without_reason_streams_unchanged(self):
        chunks = ["The REA", "L answer, with no note.", "\nSecond line R"]
        out, reason = run(chunks)
        self.assertEqual(out, "".join(chunks))
        self.assertIsNone(reason)

    def test_text_is_not_held_back_longer_than_needed(self):
        f = ReasonLineFilter()
        self.assertEqual(f.feed("Hello world"), "Hello world")
        self.assertEqual(f.feed(" RE"), " ")
        self.assertEqual(f.feed("ally"), "REally")


if __name__ == "__main__":
    unittest.main()
