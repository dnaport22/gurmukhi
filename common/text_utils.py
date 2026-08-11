"""
Script-detection and cleaning utilities for Gurmukhi text.

Sources like Sangraha give you a whole language split (e.g. "pan"), but that
split can still contain: Shahmukhi (Perso-Arabic Punjabi), romanized Punjabi,
boilerplate menus in English, or documents that are mostly numbers/URLs.
Since we specifically want a Gurmukhi-script vocabulary for the tokenizer,
we filter by the actual Unicode script content of each document rather than
trusting the source's language label.
"""
import re
import unicodedata

# Unicode block "Gurmukhi": U+0A00-U+0A7F
GURMUKHI_START, GURMUKHI_END = 0x0A00, 0x0A7F

# Gurmukhi digits, for optional stats
GURMUKHI_DIGITS = set("੦੧੨੩੪੫੬੭੮੯")

_WS_RE = re.compile(r"[ \t\u00A0]+")
_NL_RE = re.compile(r"\r\n?")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_CONTROL_CHARS_RE = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]")


def is_gurmukhi_char(ch: str) -> bool:
    return GURMUKHI_START <= ord(ch) <= GURMUKHI_END


def gurmukhi_char_ratio(text: str) -> float:
    """Fraction of non-whitespace characters that fall in the Gurmukhi block."""
    total = 0
    guru = 0
    for ch in text:
        if ch.isspace():
            continue
        total += 1
        if is_gurmukhi_char(ch):
            guru += 1
    return guru / total if total else 0.0


def is_gurmukhi_document(text: str, threshold: float = 0.5) -> bool:
    """True if the document is predominantly Gurmukhi script."""
    return gurmukhi_char_ratio(text) >= threshold


def normalize_gurmukhi(text: str) -> str:
    """
    NFC-normalize. Gurmukhi encodes several sounds with base + combining
    marks (bindi ਂ, tippi ੰ, addak ੱ, vowel signs). Mixed NFC/NFD input from
    scraped/OCR sources will otherwise silently fragment your BPE vocabulary
    into visually-identical-but-different token sequences.
    """
    return unicodedata.normalize("NFC", text)


def basic_clean(text: str, strip_urls: bool = True) -> str:
    text = normalize_gurmukhi(text)
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _NL_RE.sub("\n", text)
    if strip_urls:
        text = _URL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    text = _MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def looks_like_boilerplate(text: str, min_chars: int = 20) -> bool:
    """Cheap heuristic to drop near-empty / junk documents before dedup."""
    stripped = text.strip()
    if len(stripped) < min_chars:
        return True
    letters = sum(1 for ch in stripped if ch.isalpha())
    if letters == 0:
        return True
    return False
