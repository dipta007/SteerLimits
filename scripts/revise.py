"""Step 6: generic retry versus checker-guided revision (paper Section 5).

Both arms start from the plain instruction list and share the first answer. While an answer fails
a strict checker, the next turn shows the model its previous answer and asks again, up to three
generations. `revise` names the broken instruction sentences; `retry` only says the answer did
not follow the instructions. Each row keeps the final answer and its number of generations.

    uv run python scripts/revise.py --model qwen2.5-7b
"""

import argparse
import os

from steer import cells, checks, data, model as M

PASSES = 3
FEEDBACK = ("Your answer does not follow these instructions: {broken} Write a new, complete answer "
            "to the original task that follows every instruction.")
GENERIC = ("Your answer does not follow the instructions you were given. Write a new, complete answer "
           "to the original task that follows every instruction.")


def next_turn(first, row, instructions, arm):
    """The first request, the model's last answer, and the retry or revision request."""
    broken = [c["description"].strip() for c, ok in zip(instructions, row["strict"]) if not ok]
    ask = GENERIC if arm == "retry" else FEEDBACK.format(broken=" ".join(broken))
    return [{"role": "user", "content": first}, {"role": "assistant", "content": row["answer"]},
            {"role": "user", "content": ask}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--k", type=int, nargs="*", default=[2])
    ap.add_argument("--n", type=int, default=200, help="test tasks 0 to n-1")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    tasks = data.tasks("test", 0, args.n)
    batch_size = args.batch_size or cfg["batch_size"]
    model, tok = M.load(cfg["hf_id"])

    for s in data.instruction_sets("full_pool", args.model, args.k):
        out = f"outputs/{args.model}/revise/{s['id']}.json"
        if os.path.exists(out):
            continue
        instructions = [data.instruction(n, i) for n, i in s["members"]]
        first = [data.render(t["prompt"], instructions) for t in tasks]
        limit = data.token_limit(args.model, s["members"])

        def score(outputs, idx, p):
            rows = [checks.score(instructions, tasks[i]["prompt"], o) for i, o in zip(idx, outputs)]
            return [dict(r, generations=p) for r in rows]

        idx = list(range(len(tasks)))
        shared = score(M.generate(model, tok, [{"prompt": f, "edit": {}} for f in first], limit, batch_size), idx, 1)
        final = {"retry": list(shared), "revise": list(shared)}
        for p in range(2, PASSES + 1):
            todo = [(a, i) for a in final for i in idx if not all(final[a][i]["strict"])]
            if not todo:
                break
            requests = [{"prompt": next_turn(first[i], final[a][i], instructions, a), "edit": {}} for a, i in todo]
            rows = score(M.generate(model, tok, requests, limit, batch_size), [i for _, i in todo], p)
            for (a, i), r in zip(todo, rows):
                final[a][i] = r
        cells.save({"model": args.model, "set_id": s["id"], "judge_positions": 100,
                    "members": [list(m) for m in s["members"]],
                    "task_ids": [t["id"] for t in tasks], "arms": final}, out)
        print("done", out, flush=True)


if __name__ == "__main__":
    main()
