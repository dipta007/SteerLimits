"""CPU checks of the demo rules and the page data builder."""

import numpy as np

from steer import data, demo


def test_pick_instructions_follows_the_rule():
    order = list(data.load("instances"))
    for model in ("qwen2.5-7b", "gemma-3-4b"):
        picked = demo.pick_instructions(model)
        names, classes = [n for n, _ in picked], [c for _, c in picked]
        assert 0 < len(picked) <= 12 and len(set(names)) == len(names)
        assert set(classes) <= set(demo.CLASSES)
        assert classes == sorted(classes, key=demo.CLASSES.index)
        for c in demo.CLASSES:
            mine = [n for n, k in picked if k == c]
            assert len(mine) <= demo.PER_CLASS and mine == sorted(mine, key=order.index)
            assert all(data.single_class(model, n, 0, "installation") == c for n in mine)


def test_a_short_class_is_not_filled(monkeypatch):
    first = list(data.load("instances"))[0]
    monkeypatch.setattr(data, "single_class", lambda m, n, i, c, judged=True: "usable" if n == first else "satisfied")
    assert demo.pick_instructions("qwen2.5-7b") == [(first, "usable")]


class FakeDirections:
    def __call__(self, name, instance, layer):
        return np.array([3.0, 4.0], dtype=np.float32)


def test_sweep_arms_scale_the_frozen_dose():
    arms = demo.sweep_arms(FakeDirections(), "change_case:english_lowercase", 5, 0.2)
    assert list(arms) == ["x0", "x0.25", "x0.5", "x0.75", "x1", "x1.5", "x2", "x3", "x4", "prompted"]
    assert arms["x0"] == (False, {}) and arms["prompted"] == (True, {})
    norm = {a: float(np.linalg.norm(edit[5])) for a, (stated, edit) in arms.items() if edit}
    assert not any(stated for a, (stated, _) in arms.items() if a != "prompted")
    assert abs(norm["x2"] / norm["x1"] - 2) < 1e-5 and abs(norm["x0.25"] / norm["x1"] - 0.25) < 1e-5


def fake_row(answer, strict, valid=True, judge="yes"):
    row = {"answer": answer, "truncated": False, "loop_stopped": False, "degenerate": not valid,
           "cutoff": False, "valid": valid, "strict": [strict], "loose": [strict]}
    return dict(row, judge=judge) if valid and judge else row


def write_demo_cell(root, model, name, cls, passing_doses):
    from steer import cells
    tasks = data.tasks("test", 0, 2)
    arms = {demo.arm_name(m): [fake_row("<b>&x " * 10, m in passing_doses, judge="no" if m >= 2 else "yes"),
                               fake_row("short", False, valid=False)] for m in demo.DOSE_MULTS}
    arms["prompted"] = [fake_row("fine answer", True), fake_row("fine answer", True)]
    cells.save({"model": model, "members": [[name, 0]], "task_ids": [t["id"] for t in tasks], "arms": arms,
                "layer": 5, "dose": 0.2, "mults": demo.DOSE_MULTS, "cls": cls, "judge_positions": "all"},
               f"{root}/{model}/demo/{name.replace(':', '-')}.json")


def test_build_slider_data(tmp_path):
    import json
    from steer import pagedata as B
    out, dest = tmp_path / "outputs", tmp_path / "data"
    write_demo_cell(out, "qwen2.5-7b", "change_case:english_lowercase", "invalid gain", {2, 3, 4})
    write_demo_cell(out, "qwen2.5-7b", "keywords:letter_frequency", "invalid gain", {4})
    write_demo_cell(out, "qwen2.5-7b", "change_case:english_capital", "no gain", set())
    B.build(str(out), str(dest))
    index = json.loads((dest / "slider" / "index.json").read_text())
    assert index["mults"] == demo.DOSE_MULTS and len(index["prompts"]) == 2
    model = index["models"][0]
    assert model["id"] == "qwen2.5-7b" and model["label"] == "Qwen2.5-7B"
    assert [i["cls"] for i in model["instructions"]] == ["invalid gain", "invalid gain", "no gain"]
    first = model["instructions"][0]
    assert first["layer"] == 5 and first["dose"] == 0.2 and "lowercase" in first["text"]
    assert first["strip"]["checker"] == [0, 0, 0, 0, 0, 0, 0.5, 0.5, 0.5]
    assert first["strip"]["judge"] == [0.5] * 6 + [0, 0, 0]
    assert index["default"] == {"model": "qwen2.5-7b", "instruction": first["id"], "prompt": 0}
    cell = json.loads((dest / "slider" / first["file"]).read_text())
    assert len(cell["doses"]) == 9 and len(cell["doses"][0]) == 2 and len(cell["prompted"]) == 2
    good, bad = cell["doses"][6]
    assert good == {"answer": "<b>&x " * 10, "checker": True, "valid": True, "judge": "no", "reason": None}
    assert bad["judge"] is None and bad["valid"] is False and bad["reason"] == "degenerate"


def test_build_refuses_unjudged_answers(tmp_path):
    import json
    import pytest
    from steer import pagedata as B
    out = tmp_path / "outputs"
    write_demo_cell(out, "qwen2.5-7b", "change_case:english_lowercase", "no gain", set())
    path = out / "qwen2.5-7b" / "demo" / "change_case-english_lowercase.json"
    cell = json.loads(path.read_text())
    del cell["arms"]["prompted"][0]["judge"]
    path.write_text(json.dumps(cell))
    with pytest.raises(ValueError, match="judge"):
        B.build(str(out), str(tmp_path / "data"))


def test_build_compose_data(tmp_path):
    import json
    from steer import cells, pagedata as B
    tasks = data.tasks("test", 0, 2)
    s = data.instruction_sets("full_pool", "qwen2.5-7b", [2], 1)[0]
    arms = {a: [fake_row("an answer " * 10, a != "unedited"), fake_row("an answer " * 10, a == "hybrid", judge="no")]
            for a in B.COMPOSE_ARMS.values()}
    for rows in arms.values():
        for r in rows:
            r["strict"] = r["strict"] * 2
    cells.save({"model": "qwen2.5-7b", "members": [list(m) for m in s["members"]], "set_id": s["id"],
                "task_ids": [t["id"] for t in tasks], "arms": arms},
               f"{tmp_path}/out/qwen2.5-7b/compose/full_pool/test/{s['id']}.json")
    B.build(f"{tmp_path}/out", f"{tmp_path}/data")
    one = json.loads((tmp_path / "data/compose/index.json").read_text())["models"][0]["sets"][0]
    assert one["k"] == 2 and len(one["instructions"]) == 2
    assert one["marks"] == {"unedited": [False, False], "prompted": [True, False],
                            "steered": [True, False], "hybrid": [True, False]}
    cell = json.loads((tmp_path / "data/compose" / one["file"]).read_text())
    assert set(cell["arms"]) == {"unedited", "prompted", "steered", "hybrid"} and len(cell["prompts"]) == 2
