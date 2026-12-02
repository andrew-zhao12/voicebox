"""Dependency-free speech metrics shared by benchmark recording and validation."""

import unicodedata

PCM_RATE = 24000


def pcm_duration(audio_bytes: int) -> float:
    """Return the duration of complete 24 kHz mono PCM16 samples."""
    if type(audio_bytes) is not int or audio_bytes <= 0 or audio_bytes % 2:
        raise ValueError("TTS audio_bytes must be a positive even integer")
    return audio_bytes / 2 / PCM_RATE


def normalized(text: str) -> str:
    """Case-fold Unicode text and replace punctuation/symbols with word boundaries."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(c if c.isalnum() or c.isspace() else " " for c in folded).split())


def edit_distance(reference: list, actual: list) -> int:
    """Return Levenshtein distance using memory proportional to the hypothesis length."""
    row = list(range(len(actual) + 1))
    for i, token in enumerate(reference, 1):
        previous, row = row, [i]
        for j, received in enumerate(actual, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (token != received)))
    return row[-1]


def accuracy(reference: str, actual: str) -> dict:
    """Return error counts and rates; CER includes normalized spaces."""
    ref, hyp = normalized(reference), normalized(actual)
    words, characters = ref.split(), list(ref)
    word_errors = edit_distance(words, hyp.split())
    char_errors = edit_distance(characters, list(hyp))
    return {
        "word_errors": word_errors,
        "reference_words": len(words),
        "char_errors": char_errors,
        "reference_chars": len(characters),
        "wer": word_errors / max(len(words), 1),
        "cer": char_errors / max(len(characters), 1),
    }
