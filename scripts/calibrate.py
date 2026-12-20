"""Step 2: calibrate one frozen (layer, dose) per instruction instance and condition.

Installation leaves the instruction out of the prompt; reinforcement states it. Only the automatic
guard is used here.

  coarse  instance 0, seven layers x six doses, dev prompts 0-39. Keep one layer.
  fine    a finer dose grid at that layer, dev prompts 40-119 (40-79 on the larger models),
          instances 0-2 (instance 0 on the larger models). Freeze one dose per instance.

    uv run python scripts/calibrate.py --model qwen2.5-7b
"""

import argparse
import json
import os

from steer import calibration as C, cells, data, model as M
from steer.steering import Directions, single

CONDITIONS = {"installation": False, "reinforcement": True}  # does the prompt state the instruction?


def dose_rows(cell, doses):
    """Calibration rows of a cell whose arms are named by (layer, dose) in `doses`."""
    ref = cells.summary(cell["arms"]["unedited"])
    return C.rows_for({ld: cells.summary(cell["arms"][a]) for a, ld in doses.items()}, ref)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--constraints", nargs="*", default=None, help="default: all 25")
    ap.add_argument("--directions", default=None, help="default: outputs/<model>/directions.npz")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    root = f"outputs/{args.model}/calibration"
    dirs = Directions(args.directions or f"outputs/{args.model}/directions.npz")
    instances = [0] if cfg["large"] else [0, 1, 2]
    coarse_tasks = data.tasks("dev", 0, 40)
    fine_tasks = data.tasks("dev", 40, 40 if cfg["large"] else 80)
    model, tok = M.load(cfg["hf_id"])

    frozen = {}
    for name in args.constraints or sorted(data.load("instances")):
        for condition, stated in CONDITIONS.items():
            tag = f"{condition}_{name.replace(':', '-')}"
            doses = {f"L{L}_d{d}": (L, d) for L in cfg["layers"] for d in C.COARSE_DOSES}
            arms = {"unedited": (stated, {})}
            arms.update({a: (stated, single(dirs, name, 0, L, d)) for a, (L, d) in doses.items()})
            cell = cells.run(model, tok, args.model, [(name, 0)], coarse_tasks, arms,
                             f"{root}/coarse/{tag}_i0.json", args.batch_size, loop_stop=False)
            rows = dose_rows(cell, doses)
            layer = C.choose_layer(rows)
            grid = C.fine_grid([r for r in rows if r["layer"] == layer])

            for i in instances:
                doses = {f"L{layer}_d{d}": (layer, d) for d in grid}
                arms = {"unedited": (stated, {})}
                arms.update({a: (stated, single(dirs, name, i, L, d)) for a, (L, d) in doses.items()})
                cell = cells.run(model, tok, args.model, [(name, i)], fine_tasks, arms,
                                 f"{root}/fine/{tag}_i{i}.json", args.batch_size)
                dose = C.freeze(dose_rows(cell, doses))
                frozen.setdefault(name, {}).setdefault(str(i), {})[condition] = {"layer": layer, "dose": dose}
                print(f"{name} {condition} instance {i}: layer {layer}, dose {dose}", flush=True)

    out = f"outputs/{args.model}/frozen_settings.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({args.model: frozen}, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
