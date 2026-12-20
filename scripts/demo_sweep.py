"""Make the answers behind the dose slider of the project page.

For each demo instruction, steer with 0 to 4 times the paper's frozen dose on five test prompts.
The prompt does not state the instruction. One extra arm states it and does not steer.

    uv run python scripts/demo_sweep.py --model qwen2.5-7b
"""

import argparse

from steer import cells, data, demo, model as M
from steer.steering import Directions


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--directions", default=None, help="default: outputs/<model>/directions.npz")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    settings = data.frozen_settings(args.model)
    dirs = Directions(args.directions or f"outputs/{args.model}/directions.npz")
    tasks = data.tasks("test", 0, demo.N_PROMPTS)
    model, tok = M.load(cfg["hf_id"])

    for name, cls in demo.pick_instructions(args.model):
        layer, dose = data.setting(settings, name, 0, demo.CONDITION)
        out = f"outputs/{args.model}/demo/{name.replace(':', '-')}.json"
        cells.run(model, tok, args.model, [(name, 0)], tasks, demo.sweep_arms(dirs, name, layer, dose), out,
                  args.batch_size, condition=demo.CONDITION, judge_positions="all",
                  layer=layer, dose=dose, mults=demo.DOSE_MULTS, cls=cls)
        print("done", out, flush=True)


if __name__ == "__main__":
    main()
