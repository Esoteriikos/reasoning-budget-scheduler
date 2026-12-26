"""The prompts every model gets. Kept in one place so runs are comparable."""

from __future__ import annotations

from rbs.core import ANSWER_MARKER, Item

SYSTEM = (
    "You solve problems carefully. Reason step by step, checking your work. "
    f"When you are done, write one line that starts with '{ANSWER_MARKER}' followed by "
    "only the answer, with no units and no explanation."
)

SYSTEM_LATEX = (
    "You solve mathematics problems carefully. Reason step by step, checking your work. "
    f"When you are done, write one line that starts with '{ANSWER_MARKER}' followed by "
    "only the final answer in LaTeX, with no explanation."
)

FORCE_ANSWER = (
    "Stop reasoning now. Using the reasoning so far, write the final answer as one line "
    f"that starts with '{ANSWER_MARKER}'. Write nothing else."
)

SELF_ESTIMATE = (
    "How hard is the following problem for you to solve correctly? Reply with a single digit: "
    "1 (trivial), 2 (easy), 3 (moderate), 4 (hard), 5 (very hard). Reply with only the digit.\n\n"
)


def system_prompt(item: Item) -> str:
    return SYSTEM_LATEX if item.meta.get("answer_format") == "latex" else SYSTEM
