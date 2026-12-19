# Data

| File | What it holds |
|---|---|
| `prompts.json` | Base writing tasks in four disjoint splits: 400 `extraction`, 300 `dev`, 400 `test`, 1,000 `heldout`. Each task has an `id` and a `prompt`. |
| `instances.json` | Three fixed instances for each of the 25 IFEval constraints. An instance is the checker arguments (`kwargs`) and the instruction sentence (`description`). |
| `models.json` | For each model: the Hugging Face id, the seven candidate layers, the batch size, and the token limit. `max_new_tokens_language` gives the limit for the three instances of `language:response_language`. `large` marks the three larger models, which use fewer instances and prompts. |
| `frozen_settings.json` | The paper's frozen layer and dose for every model, constraint, instance, and condition (`installation` or `reinforcement`). The larger models have instance `0` only. |
| `single_classes.json` | The paper's outcome of every frozen setting on the test prompts: `satisfied`, `usable`, `invalid gain`, or `no gain`. `guard` uses the automatic quality guard, and `judge` also needs a yes from the LLM judge. |
| `sets.json` | Instruction sets that passed the witness screen (paper Appendix D). `full_pool` has all 25 constraints. `reinforcement` has sets whose members have usable reinforcement settings. `installation` has sets whose members have usable installation settings on Gemma-3-27B. Each member is `[constraint, instance]`. |

`scripts/calibrate.py` writes a new `frozen_settings.json` in the same format, so you can use your own settings instead of ours.

## Sources

The tasks come from three datasets. The prefix of each `id` names the source. Each task keeps the license of its source.

- `no_robots`: [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) (CC BY-NC 4.0)
- `dolly`: [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0)
- `oasst2`: [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Apache 2.0)

We kept English, open-ended tasks with no length, count, or format rule of their own, whose human reference answer has at least 250 words. We removed near-duplicate prompts.
