"""Turn demo cells into the static JSON files that the project page loads."""

import glob
import json
import os

from steer import cells, data, demo

LABELS = {"qwen2.5-7b": "Qwen2.5-7B", "gemma-3-4b": "Gemma-3-4B", "llama-3.1-8b": "Llama-3.1-8B",
          "gemma-3-27b": "Gemma-3-27B"}
COMPOSE_ARMS = {"unedited": "unedited", "prompted": "prompt_only", "steered": "layer_separated", "hybrid": "hybrid"}


def row(r):
    """One answer as the page shows it. The judge only sees answers that pass the guard."""
    if r["valid"] and "judge" not in r:
        raise ValueError("a guard-valid answer has no judge verdict; run scripts/judge.py first")
    reason = None if r["valid"] else "degenerate" if r["degenerate"] else "cutoff"
    return {"answer": r["answer"], "checker": all(r["strict"]), "valid": r["valid"],
            "judge": r["judge"] if r["valid"] else None, "reason": reason}


def good(r):
    return r["valid"] and r["judge"] == "yes"


def rate(rows, fn):
    return sum(map(fn, rows)) / len(rows)


def write(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def prompts(cell):
    text = {t["id"]: t["prompt"] for rows in data.load("prompts").values() for t in rows}
    return [{"id": i, "text": text[i], "source": i.split("/")[0]} for i in cell["task_ids"]]


def model_dirs(outputs, sub):
    return [(m, sorted(glob.glob(f"{outputs}/{m}/{sub}/*.json"))) for m in LABELS
            if glob.glob(f"{outputs}/{m}/{sub}/*.json")]


DEFAULT = {"model": "gemma-3-4b", "instruction": "change_case:english_lowercase", "prompt": 0}  # our choice


def default_example(models, doses_of):
    """DEFAULT when the data has it. Otherwise the invalid-gain instruction and prompt with the most
    doses where the checker passes and the answer is not good, on the first model that has one."""
    if any(m["id"] == DEFAULT["model"] and any(i["id"] == DEFAULT["instruction"] for i in m["instructions"])
           for m in models):
        return DEFAULT
    for m in models:
        best = None
        for ins in (i for i in m["instructions"] if i["cls"] == "invalid gain"):
            doses = doses_of[ins["file"]]
            for p in range(len(doses[0])):
                n = sum(d[p]["checker"] and not good(d[p]) for d in doses)
                if best is None or n > best[0]:
                    best = (n, ins["id"], p)
        if best:
            return {"model": m["id"], "instruction": best[1], "prompt": best[2]}
    return {"model": models[0]["id"], "instruction": models[0]["instructions"][0]["id"], "prompt": 0}


def build_slider(outputs, dest):
    models, doses_of, shared = [], {}, None
    for model, paths in model_dirs(outputs, "demo"):
        found = {}
        for path in paths:
            cell = cells.load(path)
            shared = shared or prompts(cell)
            name = cell["members"][0][0]
            doses = [[row(r) for r in cell["arms"][demo.arm_name(m)]] for m in cell["mults"]]
            file = f"{model}/{os.path.basename(path)}"
            write({"prompted": [row(r) for r in cell["arms"]["prompted"]], "doses": doses}, f"{dest}/slider/{file}")
            doses_of[file] = doses
            found[name] = {"id": name, "file": file, "text": data.instruction(name, 0)["description"],
                           "cls": cell["cls"], "layer": cell["layer"], "dose": cell["dose"],
                           "strip": {"checker": [rate(d, lambda r: r["checker"]) for d in doses],
                                     "judge": [rate(d, good) for d in doses]}}
        order = [n for n, _ in demo.pick_instructions(model) if n in found]
        models.append({"id": model, "label": LABELS[model], "instructions": [found[n] for n in order]})
    if models:
        write({"mults": demo.DOSE_MULTS, "default": default_example(models, doses_of), "models": models,
               "prompts": shared}, f"{dest}/slider/index.json")


def build_compose(outputs, dest):
    models = []
    for model, paths in model_dirs(outputs, "compose/full_pool/test"):
        sets = []
        for path in paths:
            cell = cells.load(path)
            file = f"{model}/{os.path.basename(path)}"
            arms = {a: [row(r) for r in cell["arms"][src]] for a, src in COMPOSE_ARMS.items()}
            write({"prompts": prompts(cell), "arms": arms}, f"{dest}/compose/{file}")
            sets.append({"id": cell["set_id"], "k": len(cell["members"]), "file": file,
                         "marks": {a: [r["checker"] and good(r) for r in rows] for a, rows in arms.items()},
                         "instructions": [data.instruction(n, i)["description"] for n, i in cell["members"]]})
        models.append({"id": model, "label": LABELS[model], "sets": sorted(sets, key=lambda s: (s["k"], s["id"]))})
    if models:
        write({"models": models}, f"{dest}/compose/index.json")


def build(outputs, dest):
    build_slider(outputs, dest)
    build_compose(outputs, dest)
