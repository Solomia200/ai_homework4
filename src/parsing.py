"""Extract the final answer from model output and write it in the canonical format.

Canonical format (as in train.csv):
    integer   -> "1220"
    decimal   -> "17.7"  (dot, no trailing zeros)
    fraction  -> "9/10"  (lowest terms; "8/4" becomes "2")

This module only changes how a number is written. It never decides whether the
answer should be a fraction or a decimal: that is the model's choice.
"""
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction

# A number: a fraction "3/4", a number with thousands separators "1 220",
# or a plain integer / decimal "17", "17,7", "17.70".
_SPACE = r"[ \u00a0\u202f\u2009]"
NUMBER_RE = re.compile(
    rf"-?\d+\s*/\s*\d+"                      # fraction
    rf"|-?\d{{1,3}}(?:{_SPACE}\d{{3}})+(?:[.,]\d+)?"  # 1 220 / 1 220,5
    rf"|-?\d+(?:[.,]\d+)?"                   # 17 / 17,7 / 17.70
)
MARKER_RE = re.compile(r"(?:Відповідь|Answer)\s*[:：]", re.IGNORECASE)


def _clean_latex(text: str) -> str:
    """Turn LaTeX / Markdown number notation into plain text."""
    text = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    text = text.replace("{,}", ",").replace("{.}", ".")
    text = re.sub(r"(?<=\d)\\[,;! ](?=\d{3})", "", text)  # 1\,220 -> 1220
    text = text.replace("−", "-").replace("–", "-")       # unicode minus/dash
    return text.replace("*", "").replace("$", "").replace("\\(", "").replace("\\)", "")


def normalize_number(token: str) -> str | None:
    """Write one number token in the canonical format; None if it is not a number."""
    token = re.sub(_SPACE, "", token.strip()).replace(",", ".")
    try:
        if "/" in token:
            num, den = token.split("/")
            if int(den) == 0:
                return None
            value = Fraction(int(num), int(den))
            if value.denominator == 1:
                return str(value.numerator)
            return f"{value.numerator}/{value.denominator}"
        value = Decimal(token)
    except (ValueError, InvalidOperation):
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def last_number(text: str) -> str | None:
    """Canonical form of the last number in the text."""
    matches = NUMBER_RE.findall(_clean_latex(text))
    return normalize_number(matches[-1]) if matches else None


def extract_answer(text: str) -> tuple[str | None, str]:
    """Return (canonical answer, how it was found).

    how: "marker"   - from the line after the last "Відповідь:"
         "fallback" - no usable marker, the last number in the whole text
         "none"     - no number at all
    """
    markers = list(MARKER_RE.finditer(text))
    if markers:
        line = text[markers[-1].end():].strip().split("\n")[0]
        answer = last_number(line)
        if answer is not None:
            return answer, "marker"
    answer = last_number(text)
    return (answer, "fallback") if answer is not None else (None, "none")
