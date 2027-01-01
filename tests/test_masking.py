import pytest

from src.masking import find_spans, mask_spans, parse_entities, tag_tokens


def mask(text, entities):
    return mask_spans(text, find_spans(text, entities))


def test_reads_entities_from_a_chatty_answer():
    answer = 'Sure! [{"entity": "Ali Khan", "type": "per"}] Hope that helps.'
    assert parse_entities(answer) == [("Ali Khan", "PER")]


def test_bad_items_do_not_lose_good_ones():
    answer = '["Ali", null, {"entity": 5, "type": "PER"}, {"entity": "Sara", "type": "PER"}]'
    assert parse_entities(answer) == [("Sara", "PER")]


def test_brackets_inside_the_answer():
    assert parse_entities('[note] [{"entity": "Ali [HR]", "type": "PER"}]') == [("Ali [HR]", "PER")]


def test_skips_a_list_that_is_not_the_answer():
    assert parse_entities('See [1]. [{"entity": "Ali", "type": "PER"}]') == [("Ali", "PER")]


def test_stops_at_an_empty_answer():
    # models often carry on and invent the next example
    assert parse_entities('[] Sentence: "x" [{"entity": "Ali", "type": "PER"}]') == []


def test_no_list_means_no_entities():
    assert parse_entities("I found nothing.") == []
    assert parse_entities('[{"entity": "Ali"') == []


def test_every_mention_is_tagged():
    tokens = "Ali met Sara and Ali left".split()
    tags = tag_tokens([("Ali", "PER"), ("Sara", "PER")], tokens)
    assert tags == ["B-PER", "O", "B-PER", "O", "B-PER", "O"]


def test_full_name_wins_over_first_name():
    tags = tag_tokens([("John", "PER"), ("John Smith", "PER")], ["John", "Smith", "saw", "John"])
    assert tags == ["B-PER", "I-PER", "O", "B-PER"]


def test_every_mention_is_masked():
    assert mask("Ali called. Ask Ali.", [("Ali", "PER")]) == "[REDACTED] called. Ask [REDACTED]."


@pytest.mark.parametrize("text, entity, expected", [
    ("Mail john.smith@clinic.com now", "john.smith@clinic.co", "Mail [REDACTED] now"),
    ("Mail johnsmith99@clinic.com now", "johnsmith", "Mail [REDACTED] now"),
    ("Mail o'brien@clinic.com now", "clinic", "Mail [REDACTED] now"),
    ("Mail o’brien@clinic.com now", "clinic", "Mail [REDACTED] now"),
    ("Mail a&b@clinic.com now", "clinic", "Mail [REDACTED] now"),
    ("田中さんに電話", "田中", "[REDACTED]さんに電話"),
    ("اتصل بمحمد", "محمد", "اتصل ب[REDACTED]"),
    ("_Ali Khan_ called", "Ali Khan", "_[REDACTED]_ called"),
    ("John Smith2024", "John Smith", "[REDACTED]2024"),
    ("J.Smith called", "J.", "[REDACTED]Smith called"),
    ("The Smiths", "Smith", "The [REDACTED]s"),
    ("Call Aanana", "ana", "Call A[REDACTED]"),
])
def test_names_stuck_to_other_text_are_still_masked(text, entity, expected):
    assert mask(text, [(entity, "PER")]) == expected


def test_one_missed_letter_inside_a_name_is_covered():
    assert mask_spans("Sixto called", [(0, 2), (3, 5)]) == "[REDACTED] called"


def test_gap_is_measured_before_spaces_are_trimmed():
    assert mask_spans("Call Sara Khan now", [(4, 8), (9, 14)]) == "Call [REDACTED] now"


def test_an_answer_with_no_usable_entity_does_not_read_on():
    answer = '[{"entity": "Paris", "type": "LOC"}] Sentence: [{"entity": "Ali", "type": "PER"}]'
    assert parse_entities(answer) == []


def test_runaway_brackets_do_not_crash():
    assert parse_entities("[" * 2000) == []


def test_half_found_email_is_masked_whole():
    text = "Write to john.smith@clinic.com today."
    start = text.index("john")
    assert mask_spans(text, [(start, start + len("john.smith@clinic"))]) == "Write to [REDACTED] today."


def test_full_stop_after_an_email_stays():
    text = "Write to hr@company.com."
    assert mask(text, [("hr@company.com", "EMAIL")]) == "Write to [REDACTED]."


def test_name_and_surname_become_one_mask():
    assert mask_spans("Dr. John Smith called", [(4, 8), (9, 14)]) == "Dr. [REDACTED] called"


def test_space_inside_a_span_is_kept():
    assert mask_spans("Call John now", [(4, 9)]) == "Call [REDACTED] now"


def test_separate_lines_stay_separate():
    assert mask_spans("Ali\nSara", [(0, 3), (4, 8)]) == "[REDACTED]\n[REDACTED]"


def test_nothing_found_changes_nothing():
    assert mask_spans("Hello there", []) == "Hello there"
