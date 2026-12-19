"""IFEval checkers (strict and loose) and the automatic quality guard."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "third_party"))

from absl import logging  # noqa: E402
from instruction_following_eval import instructions_registry  # noqa: E402
from langdetect import DetectorFactory  # noqa: E402

DetectorFactory.seed = 0  # langdetect is random unless seeded
logging.set_verbosity(logging.FATAL)  # IFEval logs an error for every empty text it cannot detect

REGISTRY = instructions_registry.INSTRUCTION_DICT
TERMINAL = (".", "!", "?", '"', "'", ")", "]", "*", "`", ">")
_nltk_ready = False


def _ensure_nltk():
    """IFEval counts sentences with nltk's punkt tokenizer."""
    global _nltk_ready
    if not _nltk_ready:
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.data.find(f"tokenizers/{pkg}")
            except LookupError:
                nltk.download(pkg, quiet=True)
        _nltk_ready = True


def _checker(instruction, task):
    _ensure_nltk()
    checker = REGISTRY[instruction["name"]](instruction["name"])
    kwargs = dict(instruction["kwargs"])
    if instruction["name"] == "combination:repeat_prompt":
        kwargs.setdefault("prompt_to_repeat", task)
    checker.build_description(**kwargs)
    return checker


def strict(instruction, answer, task):
    try:
        return bool(_checker(instruction, task).check_following(answer))
    except Exception:
        return False  # a checker that crashes on a broken answer counts as a failure


def loose_variants(answer):
    """IFEval's loose metric: drop the first line, the last line, or both, and/or the asterisks."""
    lines = answer.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    variants = [answer, first, last, both]
    return variants + [v.replace("*", "") for v in variants]


def loose(instruction, answer, task):
    checker = _checker(instruction, task)
    for v in loose_variants(answer):
        try:
            if checker.check_following(v):
                return True
        except Exception:
            continue
    return False


def repeated_4grams(text):
    """Share of 4-grams that repeat an earlier one. 1.0 means the text is a loop."""
    words = text.split()
    if len(words) < 5:
        return 0.0
    grams = [tuple(words[i:i + 4]) for i in range(len(words) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


def guard(answer, truncated, loop_stopped):
    """Degenerate: under 20 words or over half the 4-grams repeated. Cut off: hit the token limit
    mid-sentence, or stopped as a loop. Valid: neither."""
    degenerate = len(answer.split()) < 20 or repeated_4grams(answer) > 0.5
    cutoff = (truncated and not answer.rstrip().endswith(TERMINAL)) or loop_stopped
    return {"degenerate": degenerate, "cutoff": cutoff, "valid": not degenerate and not cutoff}


def score(instructions, task, output):
    """One output row: the answer, its guard flags, and strict and loose results per instruction."""
    answer = output["text"]
    row = {"answer": answer, "truncated": output["truncated"], "loop_stopped": output["loop_stopped"]}
    row.update(guard(answer, output["truncated"], output["loop_stopped"]))
    row["strict"] = [strict(c, answer, task) for c in instructions]
    row["loose"] = [loose(c, answer, task) for c in instructions]
    return row

