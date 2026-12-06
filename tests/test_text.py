"""Error codes must match across spellings and languages; umlauts must fold."""

from diagnostic_assist.text import canonical_codes, fold, tokenize


def test_error_code_spellings_become_one_token():
    assert canonical_codes("high pressure alarm showing E-207") == ["e207"]
    assert canonical_codes("Sul display appare E207.") == ["e207"]
    assert canonical_codes("Display flashed err 207 once") == ["e207"]
    assert canonical_codes("Fehler 207 im Display") == ["e207"]
    assert canonical_codes("Panel shows LP-01.") == ["lp01"]


def test_umlauts_and_accents_fold_to_plain_ascii():
    assert fold("Überhitzung, Lüfter, Fuß") == "ueberhitzung, luefter, fuss"
    assert fold("Fuite hydraulique au vérin de flèche") == "fuite hydraulique au verin de fleche"


def test_tokenize_drops_stopwords_and_keeps_codes():
    tokens = tokenize("The machine shows E-207 and is overheating")
    assert "e207" in tokens
    assert "the" not in tokens and "machine" not in tokens
    assert "overheating" in tokens
