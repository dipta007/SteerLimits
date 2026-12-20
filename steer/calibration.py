"""Selection rules for single-instruction settings (paper Section 2 and Appendix A).

A row is one tested (layer, dose) with its summary against the cell's unedited arm.
"""

import numpy as np

TARGET = 0.80
BOUND = 0.05
TOL = 1e-9
COARSE_DOSES = [0.05, 0.10, 0.20, 0.40, 0.80, 1.20]


def quality_ok(arm, unedited):
    """Validity drops by at most 5 points and degeneration rises by at most 5 points."""
    return (arm["validity"] >= unedited["validity"] - BOUND - TOL
            and arm["degenerate"] <= unedited["degenerate"] + BOUND + TOL)


def usable(arm, unedited, target=TARGET):
    """Guard-qualified: quality bounds hold and valid compliance reaches the target."""
    return quality_ok(arm, unedited) and arm["p_valid"][0] >= target - TOL


def rows_for(cell_summaries, unedited):
    """[{layer, dose, usable, quality_ok, p_valid}] from {(layer, dose): arm summary}, sorted."""
    return sorted(({"layer": L, "dose": d, "usable": usable(s, unedited),
                    "quality_ok": quality_ok(s, unedited), "p_valid": s["p_valid"][0]}
                   for (L, d), s in cell_summaries.items()), key=lambda r: (r["layer"], r["dose"]))


def choose_layer(rows):
    """The layer with the most usable coarse doses. Without any, the layer of the best valid
    compliance among quality-passing doses. Ties go to the shallower layer."""
    layers = sorted({r["layer"] for r in rows})
    n_usable = {L: sum(r["usable"] for r in rows if r["layer"] == L) for L in layers}
    if max(n_usable.values()) > 0:
        score = n_usable
    else:
        score = {L: max([r["p_valid"] for r in rows if r["layer"] == L and r["quality_ok"]], default=-1.0)
                 for L in layers}
    top = max(score.values())
    return min(L for L in layers if score[L] == top)


def fine_grid(rows):
    """Fine doses at the chosen layer from its coarse rows (sorted by dose).

    With a usable coarse dose: ten geometric doses between the largest non-usable dose below the
    first usable one (or 0.025) and the first higher dose that fails quality (or 1.60). Without:
    0.05 * 2^(k/3) for k = 0..15, and 1.20. The coarse doses stay in the grid.
    """
    doses = [r["dose"] for r in rows]
    good = [r["dose"] for r in rows if r["usable"]]
    if good:
        below = [r["dose"] for r in rows if r["dose"] < good[0] and not r["usable"]]
        above = [r["dose"] for r in rows if r["dose"] > good[0] and not r["quality_ok"]]
        lo, hi = (max(below) if below else 0.025), (min(above) if above else 1.60)
        extra = list(np.geomspace(lo, hi, 12)[1:-1])
    else:
        extra = [0.05 * 2 ** (k / 3) for k in range(16)] + [1.20]
    return sorted({round(float(x), 4) for x in extra + doses})


def freeze(rows):
    """The frozen dose from fine-grid rows sorted by dose.

    The middle of the longest run of usable doses (lower middle for even runs, lower run on ties).
    Without one, the quality-passing dose with the best valid compliance (lower dose on ties).
    Without that, the lowest dose. Selection always returns a positive dose.
    """
    runs, start = [], None
    for i, r in enumerate(rows + [{"usable": False}]):
        if r["usable"] and start is None:
            start = i
        elif not r["usable"] and start is not None:
            runs.append((start, i - 1))
            start = None
    if runs:
        a, b = max(runs, key=lambda ab: (ab[1] - ab[0], -ab[0]))
        return rows[a + (b - a) // 2]["dose"]
    ok = [r for r in rows if r["quality_ok"]]
    if ok:
        top = max(r["p_valid"] for r in ok)
        return min(r["dose"] for r in ok if r["p_valid"] == top)
    return rows[0]["dose"]
