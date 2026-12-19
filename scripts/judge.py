"""Step 7: add the judge's verdict to every guard-valid answer in the given cells or folders.

Guard-invalid answers are invalid anyway and are not sent. Each cell says which positions to
judge: all of them, or a fixed subset per set (200 in the held-out comparison, 100 in the tuning
and revision cells). Calibration and dev cells are skipped. Verdicts are written into the cell
files, so a stopped run resumes where it left off. Needs ANTHROPIC_API_KEY.

    uv run python scripts/judge.py outputs/qwen2.5-7b
"""

import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import anthropic

from steer import cells, data
from steer.judge import MODEL, judged_positions, verdict


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="cell files or folders")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    client = anthropic.Anthropic(max_retries=10)
    task_text = {t["id"]: t["prompt"] for rows in data.load("prompts").values() for t in rows}
    paths = [f for p in args.paths
             for f in (sorted(glob.glob(f"{p}/**/*.json", recursive=True)) if os.path.isdir(p) else [p])]
    for path in paths:
        cell = cells.load(path)
        if "judge_positions" not in cell:
            continue
        n = len(cell["task_ids"])
        k = None if cell["judge_positions"] == "all" else cell["judge_positions"]
        positions = judged_positions(cell.get("set_id"), n, k)
        if len(positions) < n:
            cell["judged"] = positions
        todo = {}  # identical answers to one task share a verdict
        for arm, rows in cell["arms"].items():
            for i in positions:
                if rows[i]["valid"] and "judge" not in rows[i]:
                    todo.setdefault((i, rows[i]["answer"]), []).append(rows[i])

        def run(key):
            i, answer = key
            return verdict(client, task_text[cell["task_ids"][i]], answer, args.model)

        try:
            with ThreadPoolExecutor(args.workers) as pool:
                for key, v in zip(todo, pool.map(run, todo)):
                    for row in todo[key]:
                        row["judge"] = v
        finally:
            cells.save(cell, path)  # keep finished verdicts if a call fails for good
        print(f"{path}: judged {len(todo)} answers", flush=True)


if __name__ == "__main__":
    main()
