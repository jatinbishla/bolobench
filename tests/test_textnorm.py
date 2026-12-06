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


def test_skeleton_pairs_english_across_scripts():
    from bench.textnorm import script_of, skeleton

    for lat, dev in [("text", "टेक्स्ट"), ("animation", "एनीमेशन"), ("click", "क्लिक"), ("window", "विंडो"), ("writer", "राइटर")]:
        assert skeleton(lat) == skeleton(dev) and script_of(lat) == "lat" and script_of(dev) == "dev"
    assert skeleton("text") != skeleton("click")


def test_canon_pair_credits_script_variants_only():
    from bench.metrics import canon_pair, mer

    ref = "इस animation पर click करें"
    rt, ht = canon_pair(ref, "इस एनीमेशन पर क्लिक करें")
    assert rt == ht  # English words written in Devanagari are credited
    assert mer([ref], ["इस एनीमेशन पर क्लिक करें"]) == 0.0
    # same-script confusion is NOT credited: "klik" and "click" are both Latin and differ after canon
    assert mer(["a click now"], ["a clack now"]) > 0.0
    # no numbers are paired, and a wrong word stays wrong
    assert mer(["गति slow set करें"], ["गति स्लो रीसेट करें"]) > 0.0
    # symmetric across runners: the credit depends only on the (ref, hyp) pair
    assert mer([ref], ["इस animation पर click करें"]) == 0.0


def test_collapse_repeats_only_loops():
    from bench.textnorm import collapse_repeats

    assert collapse_repeats("तो तो तो तो तो अब") == "तो अब"
    assert collapse_repeats("animation animation की सूची") == "animation animation की सूची"
    assert collapse_repeats("a b c a b c a b c d") == "a b c d"
    assert collapse_repeats("") == ""
    assert collapse_repeats("एक दो तीन चार") == "एक दो तीन चार"  # no loop: must terminate and keep all words
