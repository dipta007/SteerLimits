"""Step 5: the dose-tuning reference (paper Section 4).

For each set and rule, try five dose multipliers on dev tasks 200-239 and keep the one with the
highest joint valid success under the guard (then higher mean member success, then the smaller
multiplier). Run the kept multiplier once on test tasks 0-199. Layers never change, and no test
outcome is used. Compare against the same arms of scripts/compose.py on the same test tasks.

    uv run python scripts/tune_dose.py --model gemma-3-4b --pool full_pool
"""

import argparse

import numpy as np

from steer import cells, data, model as M
from steer.steering import Directions, arm

MULTS = [0.5, 0.71, 1.0, 1.41, 2.0]
RULES = ["fixed_norm", "orthogonalized", "layer_separated", "hybrid"]


def best_mult(cell, rule):
    def key(m):
        s = cells.summary(cell["arms"][f"{rule}_m{m}"])
        return s["joint"], float(np.mean(s["p_valid"])), -m
    return max(MULTS, key=key)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--pool", default="full_pool", choices=["full_pool", "reinforcement", "installation"])
    ap.add_argument("--k", type=int, nargs="*", default=None, help="instruction counts; default: all")
    ap.add_argument("--rules", nargs="*", default=RULES, choices=RULES)
    ap.add_argument("--n", type=int, default=200, help="test tasks 0 to n-1")
    ap.add_argument("--settings", default=None, help="default: the paper's data/frozen_settings.json")
    ap.add_argument("--directions", default=None, help="default: outputs/<model>/directions.npz")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    settings = data.frozen_settings(args.model, args.settings)
    dirs = Directions(args.directions or f"outputs/{args.model}/directions.npz")
    dev, test = data.tasks("dev", 200, 40), data.tasks("test", 0, args.n)
    root = f"outputs/{args.model}/tune/{args.pool}"
    model, tok = M.load(cfg["hf_id"])

    for s in data.instruction_sets(args.pool, args.model, args.k):
        members = s["members"]
        arms = {f"{r}_m{m}": arm(r, members, dirs, settings, m) for r in args.rules for m in MULTS}
        dev_cell = cells.run(model, tok, args.model, members, dev, arms, f"{root}/dev/{s['id']}.json",
                             args.batch_size, set_id=s["id"])
        mults = {r: best_mult(dev_cell, r) for r in args.rules}
        arms = {r: arm(r, members, dirs, settings, m) for r, m in mults.items()}
        cells.run(model, tok, args.model, members, test, arms, f"{root}/test/{s['id']}.json",
                  args.batch_size, set_id=s["id"], mults=mults, judge_positions=100)
        print(s["id"], mults, flush=True)


if __name__ == "__main__":
    main()
