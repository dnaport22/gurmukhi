"""Default character alphabet for Gurmukhi BPE (avoids a full-corpus pre-scan)."""
from common.text_utils import GURMUKHI_END, GURMUKHI_START


def default_gurmukhi_alphabet() -> list[str]:
    """
    Seed BPE with the Gurmukhi Unicode block plus punctuation/digits that
    commonly appear in scraped Punjabi text. Skipping the corpus pre-scan
    saves one full pass over the data at train time.
    """
    chars = [chr(c) for c in range(GURMUKHI_START, GURMUKHI_END + 1)]
    extras = (
        " ▁"  # space + metaspace marker used by the char-level pretokenizer
        "0123456789"
        ".,;:!?\"'""''()[]{}«»—–-/%@#&*+=<>|\\"
        "।॥"  # danda / double danda
        "\u00A0"  # nbsp
        "\n\t"
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"  # stray Latin in OCR
    )
    for ch in extras:
        if ch not in chars:
            chars.append(ch)
    return sorted(set(chars))
