"""Checks that the public tree is ready to release."""

from pathlib import Path

from steer import data

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", ".venv", "outputs", "third_party", "__pycache__", ".pytest_cache", "images"}
SKIP_FILES = {"uv.lock", "prompts.json", "test_release.py"}
TEXT = {".py", ".md", ".toml", ".json", ".html", ".css", ".js", ".txt", ""}
BANNED = ["Anonymous", "anonymous.4open", "orchid", "amazon", "/Users/", "/Volumes/", "LITELLM", "\u2014"]
VENDORED = ("bulma", "fontawesome")
CLASSES = {"satisfied", "usable", "invalid gain", "no gain"}


def public_files():
    for p in ROOT.rglob("*"):
        if p.is_file() and not SKIP_DIRS & set(p.relative_to(ROOT).parts) and p.name not in SKIP_FILES \
                and p.suffix in TEXT and not p.name.startswith(VENDORED) and "static/data" not in p.as_posix():
            yield p


def test_no_placeholder_identity():
    assert "Shubhashis Roy Dipta" in (ROOT / "LICENSE").read_text()
    hits = [(str(p.relative_to(ROOT)), w) for p in public_files()
            for w in BANNED if w.lower() in p.read_text(errors="ignore").lower()]
    assert not hits, hits


def test_single_classes_cover_frozen_settings():
    frozen = data.load("frozen_settings")
    assert len(frozen) == 7
    for model, constraints in frozen.items():
        for name, instances in constraints.items():
            for i, conditions in instances.items():
                for condition in conditions:
                    for judged in (False, True):
                        assert data.single_class(model, name, int(i), condition, judged) in CLASSES


def test_page_numbers_match_the_paper():
    import json
    import re
    paper = json.loads((ROOT / "docs/static/data/paper.json").read_text())
    found = re.findall(r'data-n="(\w+)">([^<]*)<', (ROOT / "docs/index.html").read_text())
    assert len(found) >= 10
    assert not [(k, v, paper[k]) for k, v in found if paper[k] != v]
