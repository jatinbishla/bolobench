"""Hand-checked metric examples. Every expected number is counted by hand in the comment above it."""

import math

import pytest

from bench import metrics as m
from bench.langtag import switch_window, tag_tokens
from bench.textnorm import normalise_raw


def test_wer_hand_checked():
    # ref 4 words, hyp replaces one and drops one -> 1 sub + 1 del = 2 errors / 4
    assert m.wer(["kal meeting hai ok"], ["kal mating hai"]) == pytest.approx(2 / 4)


def test_wer_is_corpus_level_not_mean_of_rates():
    # utt1: 1 error / 2 words, utt2: 0 errors / 8 words -> corpus 1/10, not mean(0.5, 0)=0.25
    refs = ["a b", "c d e f g h i j"]
    hyps = ["a x", "c d e f g h i j"]
    assert m.wer(refs, hyps) == pytest.approx(0.1)


def test_cer_hand_checked():
    # "cat" vs "cut": 1 substitution over 3 chars (spaces ignored)
    assert m.cer(["cat"], ["cut"]) == pytest.approx(1 / 3)


def test_mer_script_insensitive_while_wer_is_not():
    ref = ["main kal office जाऊंगा"]
    hyp = ["मैं कल ऑफिस जाऊंगा"]
    # raw: main/kal/office differ from the Devanagari spellings -> 3 sub / 4 words
    assert m.wer(ref, hyp) == pytest.approx(0.75)
    # canon: मैं->main, कल->kal, ऑफिस->office, last word identical -> 0
    assert m.mer(ref, hyp) == 0.0


def test_mer_counts_real_errors():
    # ref 4 words; hyp mishears 'refund' as 'fund' -> 1 / 4 under MER too
    assert m.mer(["please मेरा पैसा refund"], ["please मेरा पैसा fund"]) == pytest.approx(0.25)


def test_empty_reference_rates():
    assert m.wer([""], [""]) == 0.0
    assert math.isinf(m.wer([""], ["x"]))


def test_tagger_and_switch_window():
    toks = normalise_raw("kal meeting hai 5 baje").split()
    assert tag_tokens(toks) == ["hi", "en", "hi", "num", "hi"]
    # switches: kal|meeting (0,1) and meeting|hai (1,2); radius 2 -> indices 0..3 (l-1 .. r+1 clamped)
    assert switch_window(tag_tokens(toks)) == {0, 1, 2, 3}


def test_tagger_devanagari_loanword_is_english():
    assert tag_tokens(["ऑफिस", "जाना"]) == ["en", "hi"]


def test_switch_point_error_hand_checked():
    # ref: 8 words. tags: hi hi hi en hi hi hi hi  ("meeting" is the only English word)
    # switches (2,3) and (3,4); window = {1,2,3,4,5}. 8 ref words total.
    ref = "mujhe kal subah meeting pe jana hai bas"
    # error 1 in the window (meeting->mating), error 2 outside the window (bas->aur, index 7)
    hyp = "mujhe kal subah mating pe jana hai aur"
    sp = m.switch_point_error([ref], [hyp])
    assert sp["ref_words"] == 5
    assert sp["errors"] == 1
    assert sp["rate"] == pytest.approx(1 / 5)
    assert sp["n_switches"] == 2
    # overall MER has both errors: 2 / 8
    assert m.mer([ref], [hyp]) == pytest.approx(2 / 8)


def test_switch_point_no_switch_gives_zero_words():
    sp = m.switch_point_error(["mujhe kal jana hai"], ["mujhe kal jaana hai"])
    assert sp["ref_words"] == 0 and sp["rate"] == 0.0


def test_entity_number_simple():
    res = m.entity_error(["bill 350 rupaye hai", "ticket 12"], ["bill 350 rupaye hai", "ticket 13"])
    assert res == {"rate": pytest.approx(0.5), "missed": 1, "ref_entities": 2}


def test_entity_number_words_match_digits():
    res = m.entity_error(["main paanch baje aaunga"], ["main 5 baje aaunga"])
    assert res["missed"] == 0 and res["ref_entities"] == 1


def test_entity_name_script_insensitive():
    res = m.entity_error(["Rohit se baat karo"], ["रोहित से बात करो"], [["Rohit"]])
    assert res["ref_entities"] == 1 and res["missed"] == 0


def test_per_language_error_split():
    r = m.per_language_error(["kal meeting hai"], ["kal mating hai"])
    assert r["en"]["errors"] == 1 and r["en"]["ref_words"] == 1
    assert r["hi"]["errors"] == 0 and r["hi"]["ref_words"] == 2


def test_compute_all_keys():
    out = m.compute_all(["kal meeting hai"], ["kal meeting hai"])
    for k in ("wer", "cer", "mer", "switch_point_error", "entity_error", "per_language_error"):
        assert k in out
    assert out["wer"] == 0.0 and out["mer"] == 0.0


def test_alignment_ops_counts():
    ops = m.align(["a", "b", "c"], ["a", "x", "c", "d"])
    kinds = [o.kind for o in ops]
    assert kinds.count("sub") == 1 and kinds.count("ins") == 1 and kinds.count("match") == 2
