"""A cell runs several arms on the same tasks, so arms are paired. Run, save, load, summarize.

A saved cell is {"model", "members", "task_ids", "arms": {arm: [row per task]}}, plus metadata.
A row is the output of checks.score. `judge_positions` ("all", or k positions per set) tells
scripts/judge.py what to judge; cells without it use the guard alone. The judge adds "judge"
("yes", "no", or "unsure") to guard-valid rows.
"""

import json
import os

import numpy as np

from steer import checks, data


def run(model, tokenizer, model_name, members, tasks, arms, out, batch_size=None, loop_stop=True, **meta):
    """Generate and score every arm, or load the cell if `out` exists.

    arms is {name: (stated, edit)}: `stated` puts the instruction sentences in the prompt, and
    `edit` is {layer: (d,) vector}, empty for no steering. `meta` is saved with the cell.
    """
    if os.path.exists(out):
        cell = load(out)
        if list(cell["arms"]) != list(arms) or cell["task_ids"] != [t["id"] for t in tasks]:
            raise ValueError(f"{out} was made with other arms or tasks; delete it or change the output folder")
        return cell
    from steer import model as M

    instructions = [data.instruction(n, i) for n, i in members]
    requests = [{"prompt": data.render(t["prompt"], instructions if stated else []), "edit": edit}
                for stated, edit in arms.values() for t in tasks]
    outputs = M.generate(model, tokenizer, requests, data.token_limit(model_name, members),
                         batch_size or data.model_config(model_name)["batch_size"], loop_stop)
    n = len(tasks)
    rows = [checks.score(instructions, tasks[k % n]["prompt"], o) for k, o in enumerate(outputs)]
    cell = {"model": model_name, **meta, "members": [list(m) for m in members],
            "task_ids": [t["id"] for t in tasks],
            "arms": {a: rows[k * n:(k + 1) * n] for k, a in enumerate(arms)}}
    save(cell, out)
    return cell


def save(cell, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(cell, f)
    os.replace(tmp, path)


def load(path):
    with open(path) as f:
        return json.load(f)


def valid(rows, judged=False):
    """Guard validity, and with `judged` also a yes from the judge. Unsure counts as invalid."""
    out = []
    for r in rows:
        if judged and r["valid"] and "judge" not in r:
            raise ValueError("a guard-valid answer has no judge verdict; run scripts/judge.py first")
        out.append(r["valid"] and (not judged or r["judge"] == "yes"))
    return np.array(out, dtype=bool)


def passed(rows):
    """(tasks, members) strict checker results."""
    return np.array([r["strict"] for r in rows], dtype=bool).reshape(len(rows), -1)


def summary(rows, judged=False):
    """Valid compliance per member, joint valid success, validity rate, and degeneration rate."""
    v, s = valid(rows, judged), passed(rows)
    return {"p_valid": (v[:, None] & s).mean(0).tolist(), "joint": float((v & s.all(1)).mean()),
            "validity": float(v.mean()), "degenerate": float(np.mean([r["degenerate"] for r in rows]))}
