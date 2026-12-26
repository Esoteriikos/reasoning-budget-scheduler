import pytest

from rbs.stopping import SIGNALS, EarlyStop, is_looping, is_stable, stated_values


def test_stated_values_are_results_not_operands() -> None:
    assert stated_values("3 + 4 = 7, so 7 * 2 = 1,400. The total is 14 .") == ["7", "1400", "14"]


def test_a_number_still_being_streamed_is_not_a_value() -> None:
    assert stated_values("x = 1") == []
    assert stated_values("x = 3.") == []
    assert stated_values("x = 18 ") == ["18"]
    assert stated_values("x = 3.5 ") == ["3.5"]


def test_stable_needs_the_last_k_values_to_agree() -> None:
    assert is_stable("a = 14 b = 14 ", 2)
    assert not is_stable("a = 14 b = 14 ", 3)
    assert not is_stable("a = 14 b = 14 c = 15 ", 2)


def test_loop_is_a_block_repeated_back_to_back() -> None:
    assert is_looping("start here " + "let me check again " * 8)
    assert is_looping("wait " * 40)


def test_a_phrase_that_recurs_is_not_a_loop() -> None:
    text = " ".join(f"the number of apples in box w{i} grows" for i in range(12))
    assert not is_looping(text)


def test_early_stop_reports_which_signal_fired() -> None:
    assert EarlyStop()("so \\boxed{18} fits", 40) == "answered"
    assert EarlyStop()("Final answer: 18\n", 40) == "answered"
    assert EarlyStop(stable_k=2)("a = 5 b = 5 ", 40) == "stable"
    assert EarlyStop()("wait " * 40, 40) == "loop"
    assert EarlyStop()("still working on it", 40) is None


def test_quoting_the_marker_from_the_task_is_not_an_answer() -> None:
    text = "I must write a line that starts with 'Final answer:' followed by only the answer"
    assert EarlyStop()(text, 40) is None


def test_early_stop_waits_and_checks_at_intervals() -> None:
    rule = EarlyStop(min_tokens=32, every=8)
    done = "so \\boxed{18} fits"
    assert rule(done, 31) is None
    assert rule("nothing yet", 33) is None
    assert rule(done, 40) is None  # the next check is due at 41
    assert rule(done, 43) == "answered"  # chunks can jump past the exact count


@pytest.mark.parametrize("signal", SIGNALS)
def test_each_signal_works_alone(signal) -> None:
    text = "a = 5 b = 5 c = 5 \\boxed{5} " + "wait " * 40  # all three apply
    assert EarlyStop(signals=(signal,))(text, 99) == signal
    assert EarlyStop(signals=())(text, 99) is None
