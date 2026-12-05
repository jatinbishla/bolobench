from bench.textnorm import canon_word, devanagari_to_latin, normalise_canon, normalise_raw, phonetic_key


def test_raw_strips_punct_case_and_digits():
    assert normalise_raw("Hello, World! ₹10,000 की कीमत।") == "hello world 10000 की कीमत"
    assert normalise_raw("मेरा नंबर ९८७ है") == "मेरा नंबर 987 है"
    assert normalise_raw("pi is 3.14") == "pi is 3.14"


def test_devanagari_transliteration_examples():
    assert devanagari_to_latin("मैं") == "main"
    assert devanagari_to_latin("में") == "men"
    assert devanagari_to_latin("कल") == "kal"
    assert devanagari_to_latin("हैं") == "hain"


def test_loanwords_map_to_english():
    assert canon_word("ऑफिस") == canon_word("office")
    assert canon_word("मीटिंग") == canon_word("meeting")


def test_romanised_variants_unify():
    assert canon_word("nahin") == canon_word("nahi") == canon_word("nhi")
    assert canon_word("accha") == canon_word("achha")
    assert phonetic_key("samajhna") == phonetic_key("samjhna")


def test_script_insensitive_equivalence():
    assert normalise_canon("मैं कल ऑफिस जाऊंगा") == normalise_canon("main kal office jaunga")


def test_digits_untouched_by_canon():
    assert canon_word("350") == "350"
