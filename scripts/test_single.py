"""Step 3: evaluate every frozen single-instruction setting on test prompts (paper Section 3).

Arms: `unedited` and `frozen` in both conditions. Reinforcement cells also run `reuse`, the
installation setting applied while the prompt states the instruction. Test prompts 0-199 and
instances 0-2 (prompts 0-99 and instance 0 on the larger models).

    uv run python scripts/test_single.py --model qwen2.5-7b
    uv run python scripts/test_single.py --model qwen2.5-7b --settings outputs/qwen2.5-7b/frozen_settings.json
"""

import argparse

from steer import cells, data, model as M
from steer.steering import Directions, single

CONDITIONS = {"installation": False, "reinforcement": True}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=sorted(data.load("models")))
    ap.add_argument("--settings", default=None, help="default: the paper's data/frozen_settings.json")
    ap.add_argument("--constraints", nargs="*", default=None, help="default: all 25")
    ap.add_argument("--directions", default=None, help="default: outputs/<model>/directions.npz")
    ap.add_argument("--batch_size", type=int, default=None)
    args = ap.parse_args()

    cfg = data.model_config(args.model)
    settings = data.frozen_settings(args.model, args.settings)
    dirs = Directions(args.directions or f"outputs/{args.model}/directions.npz")
    instances = [0] if cfg["large"] else [0, 1, 2]
    tasks = data.tasks("test", 0, 100 if cfg["large"] else 200)
    model, tok = M.load(cfg["hf_id"])

    for name in args.constraints or sorted(data.load("instances")):
        for i in instances:
            for condition, stated in CONDITIONS.items():
                arms = {"unedited": (stated, {}),
                        "frozen": (stated, single(dirs, name, i, *data.setting(settings, name, i, condition)))}
                if condition == "reinforcement":
                    arms["reuse"] = (True, single(dirs, name, i, *data.setting(settings, name, i, "installation")))
                out = f"outputs/{args.model}/single/{condition}_{name.replace(':', '-')}_i{i}.json"
                cells.run(model, tok, args.model, [(name, i)], tasks, arms, out, args.batch_size,
                          condition=condition, judge_positions="all")
                print("done", out, flush=True)


if __name__ == "__main__":
    main()
