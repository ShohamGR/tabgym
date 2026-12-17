# TabGym

Code for the paper **TabGym: Advancing Few-Shot Tabular Learning with Tabular Language Models**.

TabGym is a framework for post-training and evaluation of open-weight LLMs on few-shot tabular
prediction. A table becomes a text prompt that holds the labeled rows and one query row. The model
gives the answer of the query row in one forward pass: class probabilities for classification, and
a distribution over 100 bins for regression.

The project page is in `docs/` (open `docs/index.html` in a browser).

## Contents

| Part | Location |
|---|---|
| Corpora, prompt rendering, training, scoring and reports | `icllm/` |
| Preprocessing, metrics and the dataset registry | `tabgym/` |
| Command-line entry point | `do_icllm.py` |
| Training recipes and evaluation renders of the paper | `configs/icllm/` |
| Figure scripts | `figures/` |
| Writers of configs and corpora, and analysis scripts | `tools/` |
| Elo ratings of the paper | `results/leaderboard/elo.csv` |
| Tests | `test/` |

## Install

The project needs Python 3.11 to 3.13. The core install has 16 direct dependencies.

```bash
pip install -e .
```

Each optional group adds the packages of one task. Install only the groups that you use.

| Group | Task | Packages |
|---|---|---|
| `train` | LoRA post-training | `trl`, `accelerate`, `wandb` |
| `score` | Scoring of LLMs | `vllm` |
| `baselines` | Tabular baselines | `catboost`, `lightgbm`, `xgboost`, `optuna`, `tabpfn`, `tabicl`, `sentence-transformers` |
| `corpus` | Selection of training tables from T4 | `nltk`, `xgboost` |
| `figures` | Figure scripts | `matplotlib` |
| `dev` | Tests | `pytest` and the packages that the tests import |

```bash
pip install -e ".[train,score]"
pip install -e ".[dev]" && pytest
```

A baseline scorer imports only the package of its own model. Thus you can install one baseline
package without the others. The scorers of ConTextTab, Kumo, Causilo and RealMLP need the packages
of those models, which are not in the `baselines` group.

`TABGYM_ARTIFACT_ROOT` is the directory for corpora, renders, checkpoints and predictions (default
`~/tabgym-artifacts`). Each config writes its paths with this token, so one config runs on each
machine.

## Build the evaluation corpora

A task is a dataset with one train and test split. Labeled rows come only from the train split, and
query rows come only from the test split.

```bash
python -m icllm.data.beyondarena_corpus --output results/corpora/beyondarena-core
python -m icllm.data.evaluation_split --corpus results/corpora/beyondarena-core/manifest.json \
    --output results/corpora/beyondarena-core/split.json \
    --generation-version beyondarena-evaluation-v1

python -m icllm.data.strable_corpus --output results/corpora/strable-core
python -m icllm.data.evaluation_split --corpus results/corpora/strable-core/manifest.json \
    --output results/corpora/strable-core/split.json --generation-version strable-evaluation-v1

python -m icllm.data.multabench_corpus --output results/corpora/multabench-core
python -m icllm.data.evaluation_split --corpus results/corpora/multabench-core/manifest.json \
    --output results/corpora/multabench-core/split.json --generation-version multabench-evaluation-v1
```

## Render, train and score

`do_icllm.py` has one subcommand for each stage.

```bash
python do_icllm.py materialize --config <render config>      # prompts of a corpus
python do_icllm.py train --config <training config>          # LoRA post-training
python do_icllm.py evaluate --config <evaluation config>     # score a checkpoint
python do_icllm.py aggregate --config <aggregation config>   # metrics for each table
```

The configs of the paper are in `configs/icllm/`:

- `*_scale_end_256k_kmix128.json` and `*_kmix128_nested_wsds.json` are the classification recipes
  for each model.
- `*_regression_tail100_kmix128_nested_wsds_bins100_chat.json` are the regression recipes.
- `*_shared*_real_target_*.json` are the evaluation renders. Each query row gets several draws of
  labeled rows, and the prompt names the real target column.
- `t4_validation_v2_*.json` are the renders of the validation set.

`tools/make_evaluation_job.py` writes the evaluation config of a checkpoint.
`python -m icllm.evaluation.episode_baselines` scores a tabular baseline on the prompts of a
render, and `python -m icllm.evaluation.episode_llm` scores an LLM that has no adapter.

## Metrics and ratings

Each task has one metric: ROC AUC for binary classification, log loss for multiclass
classification, and normalized RMSE for regression (`icllm/evaluation/protocols.py`). The Elo
ratings come from one Bradley-Terry fit over all pairs of models, with one game for each table
(`icllm/reporting/rating_table.py`).

## Leaderboard

`results/leaderboard/elo.csv` holds the Elo of each model for each table type, task and number of
labeled rows. To add a model to the page, add its rows to this file and run:

```bash
python docs/build_leaderboard.py
```

## Citation

```bibtex
@article{grunblat2026tabgym,
  title   = {TabGym: Advancing Few-Shot Tabular Learning with Tabular Language Models},
  author  = {Grunblat, Shoham and Arazi, Alan and Shapira, Eilam and Lindenbaum, Ofir and Reichart, Roi},
  year    = {2026}
}
```

## License

MIT. See `LICENSE`.
