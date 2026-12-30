"""PH ID number masking (pii_mask.py). Mirrors ilovelawyer-api's test/personal-number-mask.spec.ts:
keep the cases the same in both."""
from pii_mask import mask_ph_id_numbers


def masked(text):
    return mask_ph_id_numbers(text)[0]


def test_hides_each_id_type_next_to_its_label():
    cases = [
        ("PhilSys Number: 1234-5678-9012", "PhilSys Number: [PhilSys number hidden]"),
        ("PSN 123456789012", "PSN [PhilSys number hidden]"),
        ("PCN: 1234 5678 9012 3456", "PCN: [PhilSys number hidden]"),
        ("TIN: 123-456-789", "TIN: [TIN hidden]"),
        ("TIN 123-456-789-000", "TIN [TIN hidden]"),
        ("Taxpayer Identification No. 123-456-789-00000", "Taxpayer Identification No. [TIN hidden]"),
        ("SSS No. 3401234567", "SSS No. [SSS number hidden]"),
        ("PhilHealth PIN: 071234567891", "PhilHealth PIN: [PhilHealth number hidden]"),
        ("Pag-IBIG MID No. 1234-5678-9012", "Pag-IBIG MID No. [Pag-IBIG MID hidden]"),
        ("HDMF 123456789012", "HDMF [Pag-IBIG MID hidden]"),
    ]
    for source, expected in cases:
        assert masked(source) == expected, source


def test_hides_the_written_forms_that_need_no_label():
    out = masked("Her numbers are 34-0123456-7, 07-123456789-1 and 123-456-789-000.")
    assert out == "Her numbers are [SSS number hidden], [PhilHealth number hidden] and [TIN hidden]."
    assert mask_ph_id_numbers("34-0123456-7 and 34-0123456-8")[1] == {"SSS": 2}


def test_leaves_gr_numbers_case_numbers_amounts_dates_and_phones_alone():
    text = "; ".join([
        "G.R. No. 123456789012",
        "Civil Case No. 2024-12345",
        "PHP 1,234,567.89 and P 123456789",
        "on 2024-01-15",
        "call 0917 123 4567 or +63 917 123 4567",
        "Republic Act No. 10173",
        "mid-January, a pin of 1234",
    ])
    assert masked(text) == text


def test_wrong_length_and_next_line_are_left():
    assert masked("SSS 12345678901") == "SSS 12345678901"
    assert masked("TIN 1234567890") == "TIN 1234567890"
    assert masked("TIN\n123456789") == "TIN\n123456789"


def test_counts_without_values():
    out, hits = mask_ph_id_numbers("TIN 123-456-789, TIN 987-654-321 and SSS 34-0123456-7")
    assert hits == {"TIN": 2, "SSS": 1}
    assert "123" not in out
