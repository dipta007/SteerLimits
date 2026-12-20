"""Step 1: one steering direction per instruction instance and candidate layer.

The direction is the unit difference between two mean activations at the last input token: the
task with the instruction sentence appended, and the task alone. Seed s uses extraction prompts
80 s to 80 s + 79, so the five seeds share no prompt. The paper uses seed 0.

    uv run python scripts/extract.py --model qwen2.5-7b
"""

import argparse
import os

import numpy as np

from steer import data, model as M
from steer.steering import mean_difference

PROMPTS_PER_SEED = 80


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--out", default=None, help="default: outputs/<model>/directions.npz")
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    out = args.out or f"outputs/{args.model}/directions.npz"
    if os.path.exists(out):
        print("already done:", out)
        return
    tasks = [t["prompt"] for t in data.tasks("extraction", args.seed * PROMPTS_PER_SEED, PROMPTS_PER_SEED)]
    model, tok = M.load(cfg["hf_id"])
    layers = cfg["layers"]

    without = M.last_token_activations(model, tok, tasks, layers, args.batch_size)
    arrays = {}
    for name, instances in data.load("instances").items():
        for i in range(len(instances)):
            prompts = [data.render(t, [data.instruction(name, i)]) for t in tasks]
            with_inst = M.last_token_activations(model, tok, prompts, layers, args.batch_size)
            for L in layers:
                arrays[f"{name}|{i}|{L}"] = mean_difference(with_inst[L], without[L]).astype(np.float32)
        print("extracted", name, flush=True)

    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, **arrays)
    print("wrote", out)


if __name__ == "__main__":
    main()
