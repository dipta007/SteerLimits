"""Load the shipped data files and build prompts."""

import functools
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LANGUAGE = "language:response_language"


@functools.lru_cache(maxsize=None)
def load(name):
    with open(DATA / f"{name}.json") as f:
        return json.load(f)


def tasks(split, start=0, n=None):
    """Base tasks of one split, as [{"id", "prompt"}]."""
    rows = load("prompts")[split]
    return rows[start:] if n is None else rows[start:start + n]


def instruction(name, instance):
    """One instruction instance: {"name", "kwargs", "description"}."""
    inst = load("instances")[name][instance]
    return {"name": name, "kwargs": inst["kwargs"], "description": inst["description"]}


def render(task, instructions=()):
    """The user message: the task, then every instruction sentence, joined by spaces as in IFEval."""
    return " ".join([task.strip()] + [c["description"].strip() for c in instructions])


def model_config(model):
    return load("models")[model]


def token_limit(model, members):
    """Largest limit among the model's default and its members' response-language instances."""
    cfg = model_config(model)
    limit = cfg["max_new_tokens"]
    for name, instance in members:
        if name == LANGUAGE:
            limit = max(limit, cfg["max_new_tokens_language"][instance])
    return limit


def frozen_settings(model, path=None):
    """{constraint: {instance: {condition: {"layer", "dose"}}}} for one model."""
    if path is None:
        return load("frozen_settings")[model]
    with open(path) as f:
        return json.load(f)[model]


def single_class(model, name, instance, condition, judged=True):
    """The paper's outcome of one frozen setting: satisfied, usable, invalid gain, or no gain."""
    return load("single_classes")[model][name][str(instance)][condition]["judge" if judged else "guard"]


def setting(settings, name, instance, condition):
    """(layer, dose) of one member. Larger models have instance 0 only, which every instance reuses."""
    by_instance = settings[name]
    s = by_instance[str(instance) if str(instance) in by_instance else "0"][condition]
    return s["layer"], s["dose"]


def instruction_sets(pool, model, ks=None, max_sets=None):
    """Witness-admitted sets as [{"id", "members": [(constraint, instance)]}], by K then id.

    pool is "full_pool", or "reinforcement" or "installation" (per-model populations).
    `max_sets` keeps the first sets of each K.
    """
    by_k = load("sets")[pool]
    by_k = by_k if pool == "full_pool" else by_k.get(model, {})
    out = []
    for k, sets in sorted(by_k.items(), key=lambda kv: int(kv[0])):
        if ks is None or int(k) in ks:
            out += [{"id": s["id"], "members": [tuple(m) for m in s["members"]]} for s in sets[:max_sets]]
    return out
