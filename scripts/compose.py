"""Step 4: compose frozen settings on instruction sets (paper Section 4).

Every arm runs on the same tasks. Installation arms leave the instructions out of the prompt; the
prompt-only and hybrid arms state them.

  unedited, prompt_only                      no edit
  fixed_norm, orthogonalized, layer_separated installation settings, instructions not stated
  hybrid, hybrid_fixed_norm                  reinforcement settings, instructions stated

Paper runs (add --model):
  full pool, smaller models   --pool full_pool --split test --n 200
  held-out comparison         --pool full_pool --k 2 4 8 --max_sets 10 --split heldout --n 1000
  reinforcement members       --pool reinforcement --arms prompt_only hybrid --split test --n 200
  successful installations    --pool installation --split test --n 400   (gemma-3-27b)
  larger models               --pool full_pool --k 2 4 8 --max_sets 20 --split test --n 100

    uv run python scripts/compose.py --model gemma-3-4b --pool full_pool --k 2 --split test --n 200
"""

import argparse

from steer import cells, data, model as M
from steer.steering import ARMS, Directions, arm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--pool", default="full_pool", choices=["full_pool", "reinforcement", "installation"])
    ap.add_argument("--k", type=int, nargs="*", default=None, help="instruction counts; default: all")
    ap.add_argument("--max_sets", type=int, default=None, help="first sets per count; default: all")
    ap.add_argument("--split", default="test", choices=["dev", "test", "heldout"])
    ap.add_argument("--n", type=int, default=200, help="tasks 0 to n-1 of the split")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--settings", default=None, help="default: the paper's data/frozen_settings.json")
    ap.add_argument("--directions", default=None, help="default: outputs/<model>/directions.npz")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    settings = data.frozen_settings(args.model, args.settings)
    dirs = Directions(args.directions or f"outputs/{args.model}/directions.npz")
    tasks = data.tasks(args.split, 0, args.n)
    model, tok = M.load(cfg["hf_id"])

    for s in data.instruction_sets(args.pool, args.model, args.k, args.max_sets):
        arms = {a: arm(a, s["members"], dirs, settings) for a in args.arms}
        out = f"outputs/{args.model}/compose/{args.pool}/{args.split}/{s['id']}.json"
        cells.run(model, tok, args.model, s["members"], tasks, arms, out, args.batch_size, set_id=s["id"],
                  judge_positions=200 if args.split == "heldout" else "all")
        print("done", out, flush=True)


if __name__ == "__main__":
    main()
