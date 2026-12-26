"""Pull an answer out of model text and compare it with a gold answer."""

from __future__ import annotations

import re

from rbs.core import ANSWER_MARKER

_MARKER = re.compile(re.escape(ANSWER_MARKER), re.IGNORECASE)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def split_marker(text: str, start: int = 0) -> tuple[str, str | None]:
    """Split text at the first answer marker. Returns (before, answer_line or None).

    `start` skips text that is known to hold no marker.
    """
    m = _MARKER.search(text, max(0, start))
    if m is None:
        return text, None
    line = text[m.end() :].lstrip(" ").split("\n", 1)[0]
    return text[: m.start()], line.strip(" *")


def last_boxed(text: str) -> str | None:
    """Return the contents of the last \\boxed{...} in text, handling nested braces."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


def last_number(text: str) -> str | None:
    found = _NUMBER.findall(text)
    return found[-1] if found else None


def extract_answer(text: str, numeric: bool) -> str:
    """Best effort: the marker line, else a boxed expression, else the last number."""
    _, line = split_marker(text)
    if line:
        boxed = last_boxed(line)
        return boxed if boxed is not None else line
    boxed = last_boxed(text)
    if boxed is not None:
        return boxed
    if numeric:
        return last_number(text) or ""
    return text.strip().split("\n")[-1].strip() if text.strip() else ""


def has_answer(text: str, numeric: bool) -> bool:
    """True if text states an answer: a filled marker line, a boxed value, or any number."""
    if split_marker(text)[1] or last_boxed(text) is not None:
        return True
    return numeric and last_number(text) is not None


# --- numeric grading (GSM8K) -------------------------------------------------------------


def normalize_number(s: str) -> str:
    s = s.strip().replace(",", "").replace("$", "").replace(" ", "")
    s = s.rstrip(".")
    boxed = last_boxed(s)
    if boxed is not None:
        s = boxed
    m = _NUMBER.search(s)
    if m:
        s = m.group(0).replace(",", "")
    try:
        f = float(s)
    except ValueError:
        return s
    if f == int(f):
        return str(int(f))
    return repr(f)


def numeric_match(pred: str, gold: str) -> bool:
    p, g = normalize_number(pred), normalize_number(gold)
    if p == g:
        return True
    try:
        return abs(float(p) - float(g)) < 1e-6
    except ValueError:
        return False


# --- LaTeX grading (MATH), after the usual Hendrycks normalisation ------------------------


def _fix_fracs(s: str) -> str:
    parts = s.split("\\frac")
    out = parts[0]
    for sub in parts[1:]:
        out += "\\frac"
        if sub and sub[0] == "{":
            out += sub
            continue
        if len(sub) < 2:
            return s
        a, b, rest = sub[0], sub[1], sub[2:]
        out += "{" + a + "}" + (b if b == "{" else "{" + b + "}") + rest
    return out


def _fix_a_slash_b(s: str) -> str:
    if s.count("/") != 1:
        return s
    a, b = s.split("/")
    try:
        ia, ib = int(a), int(b)
    except ValueError:
        return s
    return f"\\frac{{{ia}}}{{{ib}}}"


def _fix_sqrt(s: str) -> str:
    return re.sub(r"\\sqrt(?!\{)(\w)", r"\\sqrt{\1}", s)


def _remove_text(s: str) -> str:
    return re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", s)


def normalize_latex(s: str) -> str:
    s = s.strip()
    boxed = last_boxed(s)
    if boxed is not None:
        s = boxed
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "").replace("%", "")
    s = _remove_text(s)
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if not s:
        return s
    if s[0] == ".":
        s = "0" + s
    if len(s.split("=")) == 2 and len(s.split("=")[0]) <= 2:
        s = s.split("=")[1]
    s = _fix_sqrt(s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    s = _fix_a_slash_b(s)
    s = s.rstrip(".")
    return s


def latex_match(pred: str, gold: str) -> bool:
    p, g = normalize_latex(pred), normalize_latex(gold)
    if p == g:
        return True
    return bool(_NUMBER.fullmatch(p) and _NUMBER.fullmatch(g)) and numeric_match(p, g)
