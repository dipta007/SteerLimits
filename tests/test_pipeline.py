"""CPU checks of the data, checkers, rules, and statistics. No model is loaded."""

import numpy as np

from steer import calibration as C, checks, data, stats
from steer.steering import compose, gram_schmidt, shared_layer, unit


def test_data_files_fit_together():
    prompts = data.load("prompts")
    assert {k: len(v) for k, v in prompts.items()} == {"extraction": 400, "dev": 300, "test": 400, "heldout": 1000}
    ids = [t["id"] for rows in prompts.values() for t in rows]
    assert len(ids) == len(set(ids))
    instances = data.load("instances")
    assert len(instances) == 25 and all(len(v) == 3 for v in instances.values())
    assert set(data.load("frozen_settings")) == set(data.load("models"))
    for s in data.instruction_sets("full_pool", None):
        assert all(name in instances for name, _ in s["members"])


def test_guard():
    long_answer = " ".join(f"word{i}" for i in range(30)) + "."
    assert checks.guard(long_answer, truncated=False, loop_stopped=False)["valid"]
    assert checks.guard("too short.", False, False)["degenerate"]
    assert checks.guard("the same four words " * 20, False, False)["degenerate"]
    assert checks.guard(long_answer[:-1], truncated=True, loop_stopped=False)["cutoff"]
    assert checks.guard(long_answer, truncated=False, loop_stopped=True)["cutoff"]


def test_checkers():
    lower = data.instruction("change_case:english_lowercase", 0)
    assert checks.strict(lower, "all lowercase here.", "task")
    assert not checks.strict(lower, "Not lowercase.", "task")
    assert checks.loose(lower, "Title Line\nthe rest is lowercase.", "task")
    repeat = data.instruction("combination:repeat_prompt", 0)
    assert checks.strict(repeat, "Write a poem. Here it is.", "Write a poem.")


def test_composition_rules():
    rng = np.random.default_rng(0)
    vecs = {(n, L): unit(rng.normal(size=16)) for n in "abc" for L in (4, 8)}

    def dirs(name, instance, layer):
        return vecs[(name, layer)]

    settings = {"a": {"0": {"installation": {"layer": 4, "dose": 0.2}}},
                "b": {"0": {"installation": {"layer": 8, "dose": 0.4}}},
                "c": {"0": {"installation": {"layer": 4, "dose": 0.3}}}}
    members = [("a", 0), ("b", 0), ("c", 0)]
    fixed = compose("fixed_norm", members, dirs, settings, "installation")
    assert list(fixed) == [4] and np.isclose(np.linalg.norm(fixed[4]), 0.3)
    separated = compose("layer_separated", members, dirs, settings, "installation", mult=2.0)
    assert np.allclose(separated[4], 0.4 * vecs[("a", 4)] + 0.6 * vecs[("c", 4)], atol=1e-6)
    Q = gram_schmidt(np.stack([vecs[(n, 4)] for n in "abc"], 1))
    assert np.allclose(Q.T @ Q, np.eye(3), atol=1e-9)
    assert shared_layer([8, 4, 8]) == 8 and shared_layer([8, 4]) == 4


def test_selection_rules():
    ref = {"validity": 0.9, "degenerate": 0.0}
    assert C.usable({"p_valid": [0.8], "validity": 0.85, "degenerate": 0.05}, ref)
    assert not C.usable({"p_valid": [0.9], "validity": 0.8, "degenerate": 0.0}, ref)
    rows = [{"layer": L, "dose": d, "usable": L == 8 and d >= 0.4, "quality_ok": d < 1.2, "p_valid": d}
            for L in (4, 8) for d in C.COARSE_DOSES]
    assert C.choose_layer(rows) == 8
    grid = C.fine_grid([r for r in rows if r["layer"] == 8])
    assert set(C.COARSE_DOSES) <= set(grid) and len(grid) == 16
    run = [{"dose": d, "usable": u, "quality_ok": True, "p_valid": 0.0}
           for d, u in [(0.1, True), (0.2, False), (0.3, True), (0.4, True), (0.5, True), (0.6, False)]]
    assert C.freeze(run) == 0.4


def test_bootstrap():
    rng = np.random.default_rng(0)
    Y = (rng.random((5, 50)) < 0.5).astype(float)
    mean, (lo, hi) = stats.set_bootstrap(Y)
    assert mean == Y.mean() and lo <= mean <= hi
    mean, (lo, hi) = stats.set_bootstrap(Y, subset=True)
    assert lo <= mean <= hi
    assert stats.prompt_bootstrap(Y[0], Y[0]) == (0.0, [0.0, 0.0])
