# How Far Can Instruction Steering Go? Coverage, Quality, and Calibration

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-blue)](https://dipta007.github.io/SteerLimits/)
[![Paper](https://img.shields.io/badge/Paper-coming%20soon-lightgrey)](https://dipta007.github.io/SteerLimits/)
[![Project Page](https://img.shields.io/badge/Project-Page-green)](https://dipta007.github.io/SteerLimits/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official code for **"How Far Can Instruction Steering Go? Coverage, Quality, and Calibration"** (ICLR 2027).

Shubhashis Roy Dipta, Azmine Toushik Wasi, Sukanta Saha, Sanatan Sushil, Md. Masudur Rahman

**Try the interactive demo: [dipta007.github.io/SteerLimits](https://dipta007.github.io/SteerLimits/).** Drag the steering dose and watch the instruction checker and a blind quality judge disagree.

## Table of Contents

- [Overview](#overview)
- [Key Findings](#key-findings)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Reproduce the Paper](#reproduce-the-paper)
- [Demo Data](#demo-data)
- [Code](#code)
- [Citation](#citation)
- [License](#license)

## Overview

Activation steering promises modular control of a language model: learn one direction per instruction, then add the directions that a request needs. We test how far this goes.

- We learn one steering direction per instruction on seven models.
- We calibrate one layer and one dose for each direction, and then freeze them.
- We combine the frozen edits to follow several instructions at once.
- We score every answer twice: with the IFEval checkers, and with an LLM judge that never sees the instruction.

We separate two uses of steering. In **installation**, the prompt does not state the instruction, so the edit must carry it. In **reinforcement**, the prompt states the instruction and the edit adds to it.

## Key Findings

| Finding | Number |
|---|---|
| Usable installations on four smaller models, automatic checks only | 4 of 300 |
| The same, after the blind judge | 0 of 300 |
| Usable reinforcements on four smaller models, automatic checks only | 35 of 300 |
| The same, after the blind judge | 18 of 300 |
| Gemma-3-27B, two instructions: composed installations against the unedited model | +35.0 points, 95% interval [13.7, 57.8] |
| Gemma-3-27B, two instructions: stating the instructions against composed installations | +17.2 points, 95% interval [11.2, 23.5] |
| Gemma-3-4B, four instructions: gain from tuning one dose per set | 20.0 points |

In short: checker-based evaluation overstates what instruction steering delivers. The few installations that work alone also compose on Gemma-3-27B, but prompting stays the baseline to beat. See the paper for all results.

## Installation

Requirements: Python 3.10 or newer, [uv](https://docs.astral.sh/uv/), and a GPU. The larger models need several GPUs, and the code spreads them over all visible GPUs.

```bash
git clone https://github.com/dipta007/SteerLimits.git
cd SteerLimits
uv sync
export ANTHROPIC_API_KEY=...   # only the judge (step 7) needs it
```

The Llama and Gemma models are gated on Hugging Face. Accept their licenses and run `uv run hf auth login` first.

Model names: `qwen2.5-7b`, `gemma-3-4b`, `llama-3.1-8b`, `phi-3-mini`, `qwen2.5-32b`, `gemma-3-27b`, `llama-3.1-70b`.

## Quick Start

Each script writes JSON files under `outputs/<model>/`. A finished file is never recomputed, so you can stop and restart any step. If a batch does not fit in memory, it is split in half automatically.

```bash
M=qwen2.5-7b
uv run python scripts/extract.py --model $M      # 1. directions
uv run python scripts/calibrate.py --model $M    # 2. frozen layer and dose (optional)
uv run python scripts/test_single.py --model $M  # 3. single instructions
uv run python scripts/compose.py --model $M      # 4. several instructions
uv run python scripts/tune_dose.py --model $M    # 5. per-set dose tuning
uv run python scripts/revise.py --model $M       # 6. retry and revision
uv run python scripts/judge.py outputs/$M        # 7. LLM judge
uv run python scripts/report.py single outputs/$M/single   # 8. tables
```

1. `extract.py` computes one direction per instruction and layer. A direction is the difference between the mean activations with and without the instruction.
2. `calibrate.py` picks a layer and a dose for each instruction on dev prompts. It is optional: steps 3 to 5 use the paper's settings in `data/frozen_settings.json` by default. To use your own, pass `--settings outputs/$M/frozen_settings.json`.
3. `test_single.py` tests each frozen setting on test prompts, for installation and for reinforcement.
4. `compose.py` combines the frozen edits on instruction sets and compares them with prompting.
5. `tune_dose.py` tunes one dose multiplier per set on dev prompts, as a reference.
6. `revise.py` gives a failed answer up to two more tries, with or without the checker's feedback.
7. `judge.py` asks Claude Sonnet 5 whether each answer does the task.
8. `report.py` prints the tables. Add `--guard` to score without the judge.

Every script prints its options with `--help`.

## Reproduce the Paper

Every script except `judge.py` and `report.py` also needs `--model $M`. Print any composition result with `report.py compose outputs/$M/compose/<pool>/<split> --vs prompt_only`.

| Paper result | Models | Commands |
|---|---|---|
| Single instructions (Section 3) | all seven | `test_single.py`, then `report.py single outputs/*/single` |
| Composition on all instructions (Section 4) | qwen2.5-7b, gemma-3-4b, llama-3.1-8b | `compose.py` |
| Held-out comparison, 2 to 8 instructions (Section 4) | same three | `compose.py --k 2 4 8 --max_sets 10 --split heldout --n 1000` |
| Instructions with usable reinforcement (Section 4) | gemma-3-4b | `compose.py --pool reinforcement --arms prompt_only hybrid` |
| Successful installations (Section 4) | gemma-3-27b | `compose.py --pool installation --n 400` |
| Larger models (Section 4 and its appendix) | qwen2.5-32b, gemma-3-27b, llama-3.1-70b | `compose.py --k 2 4 8 --max_sets 20 --n 100` |
| Dose tuning (Section 4) | qwen2.5-7b, gemma-3-4b, llama-3.1-8b | `tune_dose.py`, then `report.py tune outputs/$M/tune/full_pool/test --frozen outputs/$M/compose/full_pool/test` |
| Retry and revision (Section 5) | same three | `revise.py`, then `report.py revise outputs/$M/revise` |

Batched GPU generation is not exactly repeatable across machines, so your numbers can differ slightly from the paper.

This repository covers the main results only. It leaves out the prediction study, the decomposition study, prompt-wording variants, the IFBench transfer, the Stolfo et al. baseline, and the inverse-Gram rule.

## Demo Data

The answers on the project page come from this code. To make them again:

```bash
M=qwen2.5-7b
uv run python scripts/extract.py --model $M
uv run python scripts/demo_sweep.py --model $M     # dose slider: 0 to 4 times the frozen dose
uv run python scripts/compose.py --model $M --k 2 4 --max_sets 6 --n 3 \
    --arms unedited prompt_only layer_separated hybrid   # composition view
uv run python scripts/judge.py outputs/$M/demo outputs/$M/compose
uv run python scripts/build_demo_data.py           # writes docs/static/data
```

Use a fresh clone or an empty `outputs/` folder for this. The composition view reuses the output path of Quick Start step 4 with fewer tasks, and a finished file is never recomputed.

The demo dose grid is relative to the paper's frozen dose. It is not the calibration grid of the paper. `steer/demo.py` holds the rule that picks the demo instructions.

## Code

| Path | Contents |
|---|---|
| `steer/data.py` | Load the data files and build prompts |
| `steer/checks.py` | IFEval checkers and the automatic quality guard |
| `steer/model.py` | Model loading, the steering hook, and batched generation |
| `steer/cells.py` | Run several arms on the same tasks, save them, and summarize them |
| `steer/steering.py` | Directions and the composition rules |
| `steer/calibration.py` | Rules that pick the frozen layer and dose |
| `steer/judge.py` | The LLM judge |
| `steer/stats.py` | Paired bootstrap intervals |
| `steer/demo.py`, `steer/pagedata.py` | Rules and data files of the project page demo |
| `data/` | Prompts, instructions, sets, frozen settings, and outcome classes (see `data/README.md`) |
| `docs/` | The project page |

Run the CPU tests with `uv run pytest`.

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{dipta2027steering,
  title     = {How Far Can Instruction Steering Go? Coverage, Quality, and Calibration},
  author    = {Dipta, Shubhashis Roy and Wasi, Azmine Toushik and Saha, Sukanta and Sushil, Sanatan and Rahman, Md. Masudur},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

MIT. The IFEval checkers in `third_party/` are Apache 2.0. The prompts keep the licenses of their source datasets (see `data/README.md`).

## Contact

For questions or issues, please open a GitHub issue or write to sroydip1@umbc.edu.
