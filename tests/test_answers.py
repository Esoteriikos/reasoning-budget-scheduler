from rbs.answers import (
    extract_answer,
    has_answer,
    latex_match,
    normalize_latex,
    numeric_match,
    split_marker,
)


def test_split_marker_takes_first_line_after_marker() -> None:
    before, line = split_marker("some work\nFinal answer: 42\nmore")
    assert before == "some work\n"
    assert line == "42"
    assert split_marker("no marker") == ("no marker", None)


def test_extract_prefers_marker_then_boxed_then_last_number() -> None:
    assert extract_answer("x = 3\nFinal answer: 18", numeric=True) == "18"
    assert extract_answer("so \\boxed{\\frac{1}{2}} done", numeric=False) == "\\frac{1}{2}"
    assert extract_answer("we get 7 then 12 apples", numeric=True) == "12"
    assert extract_answer("", numeric=True) == ""


def test_numeric_match_ignores_commas_dollars_and_trailing_zero() -> None:
    assert numeric_match("$1,234.00", "1234")
    assert numeric_match("18.", "18")
    assert not numeric_match("19", "18")
    assert not numeric_match("", "18")


def test_latex_normalisation_matches_equivalent_forms() -> None:
    assert normalize_latex("\\left( 3, \\frac{\\pi}{2} \\right)") == "(3,\\frac{\\pi}{2})"
    assert latex_match("\\boxed{\\dfrac{1}{2}}", "\\frac12")
    assert latex_match("0.5", "\\frac{1}{2}")
    assert latex_match("\\text{(A)}", "(A)")
    assert latex_match("10", "10.0")
    assert not latex_match("\\frac{1}{3}", "\\frac{1}{2}")


def test_marker_matches_bold_and_other_case() -> None:
    assert split_marker("work **Final Answer:** 42")[1] == "42"
    assert extract_answer("**Final answer: 1,200**", numeric=True) == "1,200"


def test_has_answer_needs_a_filled_marker_for_latex() -> None:
    assert has_answer("Final answer: x+1", numeric=False)
    assert not has_answer("Final answer:", numeric=False)
    assert not has_answer("got 7 so far", numeric=False)
    assert has_answer("got 7 so far", numeric=True)
