"""Task 1 component: normalisation and tokenisation."""
import re
import unicodedata

# Words (with internal apostrophes/hyphens), numbers, or single punctuation marks.
TOKEN_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*|\d+|[^\w\s]", re.UNICODE)


def normalise(text: str) -> str:
    """Unicode NFC, collapse whitespace."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def tokenise(text: str) -> list[str]:
    return TOKEN_RE.findall(normalise(text))


def is_word(token: str) -> bool:
    return token[:1].isalpha()