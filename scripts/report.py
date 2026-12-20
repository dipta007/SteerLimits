"""Step 8: print the paper's main numbers from saved cells.

  single   frozen single-instruction classes under the guard and under guard + judge, the effect of
           reusing installation settings in reinforcement, and how many instances reach 80%
           under each scoring rule
  compose  joint valid success per arm with 95% intervals; --vs ARM adds paired differences
  tune     tuned minus frozen for each rule, paired with the compose cells of the same sets
  revise   success after the first and the last generation, and revise minus retry

Validity is the guard and the judge unless --guard is given. Cells judged on a subset use only
their judged positions.

    uv run python scripts/report.py single outputs/qwen2.5-7b/single
    uv run python scripts/report.py compose outputs/gemma-3-4b/compose/full_pool/test --vs prompt_only
    uv run python scripts/report.py tune outputs/gemma-3-4b/tune/full_pool/test --frozen outputs/gemma-3-4b/compose/full_pool/test
    uv run python scripts/report.py revise outputs/qwen2.5-7b/revise
"""

import argparse
import collections
import glob

import numpy as np

from steer import calibration as C, cells
from steer.stats import prompt_bootstrap, set_bootstrap


def load_folder(folder):
    return [cells.load(p) for p in sorted(glob.glob(f"{folder}/*.json"))]


def success(rows, judged):
    return cells.valid(rows, judged) & cells.passed(rows).all(1)


def positions(cell):
    return cell.get("judged", list(range(len(cell["task_ids"]))))


def matrix(group, arm, judged, fn=success, like=None):
    """(sets, judged positions) of fn per answer. `like` gives the cells whose positions to use."""
    return np.stack([fn([c["arms"][arm][i] for i in positions(p)], judged) for c, p in zip(group, like or group)])


def by_k(group):
    out = collections.defaultdict(list)
    for c in group:
        out[len(c["members"])].append(c)
    return sorted(out.items())


def fmt(mean, ci):
    return f"{100 * mean:5.1f} [{100 * ci[0]:5.1f}, {100 * ci[1]:5.1f}]"


def p_valid(cell, arm, judged=False):
    return cells.summary(cell["arms"][arm], judged)["p_valid"][0]


def installation_effect(cell, judged):
    """Unedited below 80%, and the edit adds at least 20 points with a paired interval above zero."""
    y = [cells.valid(cell["arms"][a], judged) & cells.passed(cell["arms"][a])[:, 0] for a in ("frozen", "unedited")]
    gain, (lo, _) = prompt_bootstrap(*y)
    return p_valid(cell, "unedited", judged) < C.TARGET - C.TOL and gain >= 0.20 - C.TOL and lo > 0


def classify(cell, judged):
    """One of: satisfied, usable, invalid gain (compliance rises only in invalid answers), no gain."""
    ref, arm = (cells.summary(cell["arms"][a], judged) for a in ("unedited", "frozen"))
    if ref["p_valid"][0] >= C.TARGET - C.TOL:
        return "satisfied"
    if C.usable(arm, ref) and (cell["condition"] == "reinforcement" or installation_effect(cell, judged)):
        return "usable"
    strict_gain = cells.passed(cell["arms"]["frozen"]).mean() - cells.passed(cell["arms"]["unedited"]).mean()
    return "invalid gain" if strict_gain >= 0.20 - C.TOL else "no gain"


def single(args):
    views = ["guard"] if args.guard else ["guard", "judge"]
    rules = {"loose": lambda rows: np.mean([all(r["loose"]) for r in rows]),
             "strict": lambda rows: cells.passed(rows).mean(),
             "strict + guard": lambda rows: cells.summary(rows)["p_valid"][0],
             "strict + guard + judge": lambda rows: cells.summary(rows, True)["p_valid"][0]}
    if args.guard:
        rules.pop("strict + guard + judge")
    print(f"{'model':14} {'n':>4} | usable installation | usable reinforcement | already satisfied")
    print(f"{'':14} {'':>4} |   guard   judge     |   guard   judge      |   guard   judge")
    reach, everything = collections.Counter(), []
    for folder in args.folders:
        group = load_folder(folder)
        everything += group
        counts = collections.Counter((c["condition"], classify(c, v == "judge"), v) for c in group for v in views)
        for c in group:
            for a in ("unedited", "frozen"):
                for rule, rate in rules.items():
                    reach[(rule, c["condition"], a)] += rate(c["arms"][a]) >= C.TARGET - C.TOL

        def col(cond, cls):
            judge = counts[(cond, cls, "judge")] if "judge" in views else "-"
            return f"{counts[(cond, cls, 'guard')]:>7} {judge:>7}   "

        n = sum(c["condition"] == "installation" for c in group)
        print(f"{group[0]['model']:14} {n:>4} | {col('installation', 'usable')} | "
              f"{col('reinforcement', 'usable')} | {col('reinforcement', 'satisfied')}")

    effect = {(c["model"], tuple(c["members"][0])) for c in everything
              if c["condition"] == "installation" and installation_effect(c, False)}
    pairs = [c for c in everything if c["condition"] == "reinforcement" and (c["model"], tuple(c["members"][0])) in effect]
    if pairs:
        reuse = [p_valid(c, "reuse") - p_valid(c, "unedited") for c in pairs]
        tuned = [p_valid(c, "frozen") - p_valid(c, "unedited") for c in pairs]
        print(f"\nReinforcement on the {len(pairs)} instances with an installation effect (guard, points):"
              f" reusing the installation setting changes compliance by a median of {100 * np.median(reuse):.1f}"
              f" (largest loss {100 * max(0.0, -min(reuse)):.1f}); the reinforcement setting adds a median of"
              f" {100 * np.median(tuned):.1f}")
    print("\nInstances reaching 80% compliance (unedited / edited):")
    for rule in rules:
        print(f"  {rule:24} installation {reach[(rule, 'installation', 'unedited')]:>4} / "
              f"{reach[(rule, 'installation', 'frozen')]:<4}  reinforcement "
              f"{reach[(rule, 'reinforcement', 'unedited')]:>4} / {reach[(rule, 'reinforcement', 'frozen')]}")


def compose(args):
    judged = not args.guard
    for K, group in by_k(load_folder(args.folders[0])):
        subset = any("judged" in c for c in group)
        print(f"\nK = {K}, {len(group)} sets" + (" (judged subset)" if subset else ""))
        for arm in group[0]["arms"]:
            Y = matrix(group, arm, judged)
            line = f"  {arm:18} {fmt(*set_bootstrap(Y, subset))}"
            if args.vs and arm != args.vs:
                D = Y.astype(float) - matrix(group, args.vs, judged)
                line += f"   minus {args.vs}: {fmt(*set_bootstrap(D, subset))}"
            print(line)


def tune(args):
    judged = not args.guard
    frozen = {c["set_id"]: c for c in load_folder(args.frozen)}
    for K, group in by_k(load_folder(args.folders[0])):
        subset = any("judged" in c for c in group)
        paired = [frozen[c["set_id"]] for c in group]
        print(f"\nK = {K}, {len(group)} sets")
        for rule in group[0]["arms"]:
            T = matrix(group, rule, judged).astype(float)
            F = matrix(paired, rule, judged, like=group)
            P = matrix(paired, "prompt_only", judged, like=group)
            print(f"  {rule:16} tuned {fmt(*set_bootstrap(T, subset))}   tuned minus frozen "
                  f"{fmt(*set_bootstrap(T - F, subset))}   tuned minus prompt_only {fmt(*set_bootstrap(T - P, subset))}")


def revise(args):
    judged = not args.guard

    def first(rows, j):
        return success(rows, j) & (np.array([r["generations"] for r in rows]) == 1)

    for K, group in by_k(load_folder(args.folders[0])):
        subset = any("judged" in c for c in group)
        print(f"\nK = {K}, {len(group)} sets")
        final = {}
        for arm in ("retry", "revise"):
            F0, final[arm] = matrix(group, arm, judged, first), matrix(group, arm, judged).astype(float)
            gens = np.mean([[c["arms"][arm][i]["generations"] for i in positions(c)] for c in group])
            print(f"  {arm:7} first {fmt(*set_bootstrap(F0, subset))}   final {fmt(*set_bootstrap(final[arm], subset))}"
                  f"   gain {fmt(*set_bootstrap(final[arm] - F0, subset))}   generations {gens:.2f}")
        print(f"  revise minus retry {fmt(*set_bootstrap(final['revise'] - final['retry'], subset))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("table", choices=["single", "compose", "tune", "revise"])
    ap.add_argument("folders", nargs="+", help="cell folders (single takes several, one per model)")
    ap.add_argument("--guard", action="store_true", help="validity from the guard alone")
    ap.add_argument("--vs", default=None, help="compose: arm to subtract, such as prompt_only")
    ap.add_argument("--frozen", default=None, help="tune: compose folder with the frozen arms")
    args = ap.parse_args()
    if args.table == "tune" and not args.frozen:
        ap.error("tune needs --frozen, the compose folder of the same sets")
    {"single": single, "compose": compose, "tune": tune, "revise": revise}[args.table](args)


if __name__ == "__main__":
    main()
