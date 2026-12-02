"""Text normalisation for short, messy, multilingual service text.

Deliberately simple: casefold, fold accents and German umlauts, turn error codes
into one canonical token, drop a small stopword list. No stemming: it helps one
language and hurts the others, and the dense channel covers paraphrases.
"""

from __future__ import annotations

import re
import unicodedata

# "E-207", "E207", "LP-01" -> "e207", "lp01"
_LETTER_CODE = re.compile(r"\b([a-z]{1,3})-?(\d{2,4})\b")
# "err 207", "error 207", "Fehler 207", "errore 207" -> "e207"
_WORD_CODE = re.compile(r"\b(?:err|error|errore|erreur|fehler|code|codice)\s*[:#]?\s*(\d{2,4})\b")
_TOKEN = re.compile(r"[a-z0-9]+")
_UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})

STOPWORDS = frozenset(
    # en
    "a an the and or of to in on at is it its it's this that with from for by be was are"
    " has have had after about when then there no not any all very approx approximately"
    " machine unit customer reported"
    # de
    " der die das den dem des ein eine einer und oder ist im in am an auf mit von zu bei"
    " wird nicht kein keine maschine"
    # fr
    " le la les un une des du de et ou est au aux en sur avec sous pas machine"
    # it
    " il lo la gli le un una di da e o che con per sul dopo circa non macchina".split()
)


def fold(text: str) -> str:
    """Lowercase, umlauts to ae/oe/ue, strip remaining accents."""
    text = text.casefold().translate(_UMLAUTS)
    text = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in text if not unicodedata.combining(ch))


def canonical_codes(text: str) -> list[str]:
    """Error codes found in the text, in canonical form ("e207")."""
    folded = fold(text)
    codes = [f"e{num}" for num in _WORD_CODE.findall(folded)]
    codes += [f"{letters}{num}" for letters, num in _LETTER_CODE.findall(folded)]
    return list(dict.fromkeys(codes))


def normalize(text: str) -> str:
    """Folded text with codes replaced by their canonical token."""
    folded = fold(text)
    folded = _WORD_CODE.sub(lambda m: f" e{m.group(1)} ", folded)
    folded = _LETTER_CODE.sub(lambda m: f" {m.group(1)}{m.group(2)} ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(normalize(text))
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
