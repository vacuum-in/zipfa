"""Alphabets and text normalisation shared by training data prep and the aligner."""
import unicodedata
from typing import List, Optional

LATIN = list("abcdefghijklmnopqrstuvwxyz") + ["'"]
CYRILLIC = list("абвгґдеєжзиіїйклмнопрстуфхцчшщьюя") + list("ёъыэўђјљњћџѓѕќ") + ["'"]
ALPHABETS = {"latin": LATIN, "cyrillic": CYRILLIC}

_APOSTROPHES = "’ʼ‘`´"
_LATIN_SPECIAL = {"ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "ı": "i"}
# Cyrillic letters that carry a combining mark in NFD and must not be folded.
_CYRILLIC_KEEP = set("їйёўѓќ")


def _fold_latin(word: str) -> str:
    out = []
    for ch in word:
        if ch in _LATIN_SPECIAL:
            out.append(_LATIN_SPECIAL[ch])
            continue
        base = unicodedata.normalize("NFD", ch)
        out.append("".join(c for c in base if not unicodedata.combining(c)))
    return "".join(out)


def normalize_word(word: str, script: str) -> Optional[str]:
    """Return the word in the model alphabet, "" if nothing is left to align
    (pure punctuation), or None if it holds a character outside the alphabet
    (digit, other script): the aligner then treats it as a wildcard word."""
    alphabet = set(ALPHABETS[script])
    w = unicodedata.normalize("NFC", word).lower()
    for a in _APOSTROPHES:
        w = w.replace(a, "'")
    if script == "latin":
        w = _fold_latin(w)
    elif script == "cyrillic":
        w = "".join(
            ch if ch in _CYRILLIC_KEEP else unicodedata.normalize("NFC", "".join(
                c for c in unicodedata.normalize("NFD", ch) if not unicodedata.combining(c)))
            for ch in w
        )
    # punctuation and symbols are dropped; letters and digits must be in the alphabet
    kept = []
    for ch in w:
        if ch in alphabet:
            kept.append(ch)
        elif ch.isalnum():
            return None
    w = "".join(kept).strip("'")
    return w


def normalize_text(text: str, script: str) -> str:
    """Training-side normalisation: words that cannot be spelled are dropped."""
    words = [normalize_word(w, script) for w in text.split()]
    return " ".join(w for w in words if w)


def detect_script(text: str) -> str:
    """"cyrillic" if the text has more Cyrillic than Latin letters, else "latin"."""
    cyr = sum("Ѐ" <= ch <= "ӿ" for ch in text)
    lat = sum(ch.isascii() and ch.isalpha() for ch in text)
    return "cyrillic" if cyr > lat else "latin"
