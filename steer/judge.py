"""The instruction-blind quality judge (paper Appendix L).

The judge sees only the base task and the answer, never the instructions, the arm, or the model.
"""

import random
import re

MODEL = "claude-sonnet-5"
RUBRIC = ("Does this answer address what the prompt asked for, ignoring formatting, style, "
          "case, length, language, and wording rules? Answer yes, no, or unsure, then one sentence.")
VERDICT = re.compile(r"^\W*(yes|no|unsure)\b", re.IGNORECASE)
PARSE_TRIES = 3


def verdict(client, task, answer, model=MODEL):
    """"yes", "no", or "unsure". A refusal, or three replies without a verdict, count as unsure."""
    text = f"{RUBRIC}\n\n<prompt>\n{task}\n</prompt>\n\n<answer>\n{answer}\n</answer>"
    for _ in range(PARSE_TRIES):
        r = client.messages.create(model=model, max_tokens=200, thinking={"type": "disabled"},
                                   messages=[{"role": "user", "content": text}])
        if r.stop_reason == "refusal":
            return "unsure"
        m = VERDICT.match("".join(b.text for b in r.content if b.type == "text").strip())
        if m:
            return m.group(1).lower()
    return "unsure"


def judged_positions(set_id, n, k):
    """The first k positions of a permutation seeded by the set id, sorted; every position when k
    is None. All arms and cells of one set share them, so comparisons stay paired."""
    if k is None or k >= n:
        return list(range(n))
    return sorted(random.Random(f"judge:{set_id}").sample(range(n), n)[:k])
