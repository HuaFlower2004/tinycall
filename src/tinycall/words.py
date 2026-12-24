"""Where the words of a request start and end. Text can only be copied as whole words."""

from __future__ import annotations

import unicodedata


def stands_in(text: str, request: str) -> bool:
    """Whether the request has this text, and not only as a part of longer words."""
    words = find_words(request)
    starts, ends = {start for start, _ in words}, {end for _, end in words}
    position = request.find(text)
    while position >= 0:
        if position in starts and position + len(text) in ends:
            return True
        position = request.find(text, position + 1)
    return False


def find_words(text: str) -> list[tuple[int, int]]:
    """Where the words of a text start and end.

    Letters and digits stick together. Every other sign is a word of its own, and so is every
    character of a script that puts no spaces between words.
    """
    words: list[tuple[int, int]] = []
    in_word = False
    for position, char in enumerate(text):
        category = unicodedata.category(char)[0]
        letter = category in "LN" and not _written_without_spaces(char)
        accent = category == "M" and bool(words) and words[-1][1] == position
        if accent or (letter and in_word):
            words[-1] = (words[-1][0], position + 1)
        elif char.isspace():
            in_word = False
        else:
            words.append((position, position + 1))
            in_word = letter
    return words


def _written_without_spaces(char: str) -> bool:
    code = ord(char)
    return (
        0x0E00 <= code <= 0x0EFF  # Thai, Lao
        or 0x1000 <= code <= 0x109F  # Burmese
        or 0x1780 <= code <= 0x17FF  # Khmer
        or 0x3040 <= code <= 0x30FF  # Japanese
        or 0x3400 <= code <= 0x9FFF  # Chinese
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x323AF
    )
