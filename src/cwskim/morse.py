"""Morse code: the table, text to keying, and element strings back to text.

Timing follows the PARIS standard: a dit is one unit, a dah three, the gap
inside a character one, between characters three, between words seven.
At W words per minute a unit lasts 1.2 / W seconds.
"""

CODE = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
    "0": "-----", "1": ".----", "2": "..---", "3": "...--", "4": "....-",
    "5": ".....", "6": "-....", "7": "--...", "8": "---..", "9": "----.",
    "/": "-..-.", "?": "..--..", "=": "-...-", ".": ".-.-.-", ",": "--..--",
    "+": ".-.-.",
}
DECODE = {v: k for k, v in CODE.items()}

UNKNOWN = "*"


def unit_seconds(wpm: float) -> float:
    """Length of one dit at this speed (PARIS timing)."""
    return 1.2 / wpm


def to_elements(text: str) -> list[tuple[bool, int]]:
    """Text to a list of (key down, length in units).

    The list starts with the first mark and ends with the last; the caller
    adds any silence before or after. Characters without a Morse code are
    skipped. Runs of spaces count as one word gap.
    """
    out: list[tuple[bool, int]] = []
    words = [w for w in text.upper().split() if any(c in CODE for c in w)]
    for wi, word in enumerate(words):
        chars = [c for c in word if c in CODE]
        for ci, ch in enumerate(chars):
            for ei, el in enumerate(CODE[ch]):
                out.append((True, 1 if el == "." else 3))
                if ei < len(CODE[ch]) - 1:
                    out.append((False, 1))
            if ci < len(chars) - 1:
                out.append((False, 3))
        if wi < len(words) - 1:
            out.append((False, 7))
    return out


def decode_symbol(symbol: str) -> str:
    """One character's dots and dashes to the character, or UNKNOWN."""
    return DECODE.get(symbol, UNKNOWN)


def text_units(text: str) -> int:
    """Length of the text in units, without trailing silence."""
    return sum(n for _, n in to_elements(text))
