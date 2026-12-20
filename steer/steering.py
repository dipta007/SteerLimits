"""Steering directions and the rules that turn frozen settings into edits. NumPy only.

An edit is {layer: (d,) vector}. model.steering adds ||h|| times the vector at every position.
"""

import collections

import numpy as np

from steer.data import setting


def unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def mean_difference(with_instruction, without):
    """Unit difference of the mean activations with and without the instruction, (n, d) each."""
    return unit(with_instruction.mean(0) - without.mean(0))


class Directions:
    """Unit directions saved by scripts/extract.py, looked up by (constraint, instance, layer)."""

    def __init__(self, path):
        with np.load(path) as z:
            self.arrays = {k: z[k] for k in z.files}

    def __call__(self, name, instance, layer):
        return self.arrays[f"{name}|{instance}|{layer}"].astype(np.float64)


def single(dirs, name, instance, layer, dose):
    return {layer: (dose * unit(dirs(name, instance, layer))).astype(np.float32)}


def shared_layer(layers):
    """Most common layer, ties toward the smaller index."""
    counts = collections.Counter(layers)
    top = max(counts.values())
    return min(L for L in counts if counts[L] == top)


def gram_schmidt(D):
    """Orthonormal columns in the given order; a column parallel to earlier ones becomes zero."""
    out, basis = np.zeros_like(D), []
    for k in range(D.shape[1]):
        v = D[:, k].copy()
        for b in basis:
            v -= (b @ v) * b
        if np.linalg.norm(v) > 1e-9:
            out[:, k] = v / np.linalg.norm(v)
            basis.append(out[:, k])
    return out


def compose(rule, members, dirs, settings, condition, mult=1.0):
    """The edit for a set of members [(constraint, instance)] from their frozen settings.

    layer_separated  each member at its own layer and dose; members on one layer add up
    fixed_norm       unit sum of the members' directions at the shared layer, times the mean dose
    orthogonalized   as fixed_norm, after Gram-Schmidt in set order

    `mult` scales every dose (the per-set dose tuning of the reference).
    """
    placed = [setting(settings, name, instance, condition) for name, instance in members]
    if rule == "layer_separated":
        edit = {}
        for (name, instance), (L, dose) in zip(members, placed):
            edit[L] = edit.get(L, 0.0) + mult * dose * unit(dirs(name, instance, L))
        return {L: v.astype(np.float32) for L, v in edit.items()}
    L = shared_layer([layer for layer, _ in placed])
    dose = mult * float(np.mean([d for _, d in placed]))
    D = np.stack([dirs(name, instance, L) for name, instance in members], axis=1)
    if rule == "orthogonalized":
        D = gram_schmidt(D)
    elif rule != "fixed_norm":
        raise ValueError(f"unknown rule {rule!r}")
    return {L: (dose * unit(D.sum(1))).astype(np.float32)}


# name: (instructions stated in the prompt, composition rule, frozen settings used)
ARMS = {
    "unedited": (False, None, None),
    "fixed_norm": (False, "fixed_norm", "installation"),
    "orthogonalized": (False, "orthogonalized", "installation"),
    "layer_separated": (False, "layer_separated", "installation"),
    "prompt_only": (True, None, None),
    "hybrid": (True, "layer_separated", "reinforcement"),
    "hybrid_fixed_norm": (True, "fixed_norm", "reinforcement"),
}


def arm(name, members, dirs, settings, mult=1.0):
    """(stated, edit) of a composition arm, as steer.cells.run takes it."""
    stated, rule, condition = ARMS[name]
    return stated, (compose(rule, members, dirs, settings, condition, mult) if rule else {})
