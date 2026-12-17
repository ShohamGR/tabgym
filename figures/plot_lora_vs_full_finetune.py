"""LoRA against full finetuning for Qwen3.5-2B on classification.

The three runs train Qwen3.5-2B on the 256k-table k-mix-128 corpus with the
same WSD-S schedule. The LoRA run trains a rank-16 adapter at a learning rate
of 5e-5. The two full-finetune runs train all weights at 2e-6 and 5e-6. The
script reads the step-16000 cells of each run on the shared-support real-target
renders at the 64k prompt budget (8 draws up to k=32, 4 draws at k=64 and
k=128).

The figure shows the mean protocol metric against k: ROC AUC on the binary
tables (top row) and log loss on the multiclass tables (bottom row), one column
for each suite. In each cell, the script uses only the tables that all three
runs scored. The table sidecar gives the paired difference of each
full-finetune run from LoRA, pooled over k. The script takes the mean over the
tables and k of a dataset, then the mean over the datasets. The 95% interval
comes from a bootstrap over datasets. A positive difference means that the
full-finetune run is better (``tabgym.benchmark.utility.contrast``).

Usage:
    python figures/plot_lora_vs_full_finetune.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.figure_paths import figure_path
from figures.legend_order import strongest_first
from figures.paper_style import paper_fonts, text_size
from tabgym.data.label_guard import uncorrected_tables
from tabgym.benchmark.utility import contrast

RUNS = Path("results/aggregations/scale-end-v1/runs")
STEP = 16000
#: run directory -> (legend label, colour)
MODELS = {
    "tables-256k-kmix128-nested-wsds-qwen35-2b": ("LoRA (5e-5)", "tab:blue"),
    "tables-256k-kmix128-nested-wsds-qwen35-2b-fullft-lr2e-6": ("Full FT (2e-6)", "tab:orange"),
    "tables-256k-kmix128-nested-wsds-qwen35-2b-fullft-lr5e-6": ("Full FT (5e-6)", "tab:red"),
}
REFERENCE = "tables-256k-kmix128-nested-wsds-qwen35-2b"
#: suite -> (title, corpus label stem). STRABLE uses its own target-name map.
SUITES = {
    "beyondarena": ("BeyondArena", "beyondarena-shared{s}-real-target-budget64k"),
    "strable": ("STRABLE", "strable-shared{s}-real-target-v2-budget64k"),
    "multabench": ("MulTaBench", "multabench-full-shared{s}-real-target-budget64k"),
}
SHOTS = (4, 8, 16, 32, 64, 128)
KINDS = (("binary", "roc_auc", "ROC AUC"), ("multiclass", "log_loss", "Log loss"))
OUT = figure_path("lora-vs-full-finetune.png")
REPLICATES = 2000
SEED = 20261201


def draws(k: int) -> int:
    return 8 if k <= 32 else 4


def cell_values(run: str, suite: str, k: int) -> dict[str, tuple[str, str, float]] | None:
    """{table_id: (kind, dataset, value)} of one finished cell, or None."""

    label = SUITES[suite][1].format(s=draws(k))
    path = RUNS / run / "evaluations" / label / f"k{k}-step{STEP}" / "aggregation" / "aggregation.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    dropped = uncorrected_tables(payload, path)
    values = {}
    for row in payload["table_metrics"]:
        if row.get("task_type", "classification") != "classification" or row["table_id"] in dropped:
            continue
        value = row["metrics"].get(f"protocol_{row['protocol_metric']}")
        if value is not None and np.isfinite(value):
            values[row["table_id"]] = (row["protocol_kind"], row["source_family_id"], float(value))
    return values


def paired_tables() -> pd.DataFrame:
    """One row per (suite, k, table, run), on the tables that every run scored."""

    rows = []
    for suite in SUITES:
        for k in SHOTS:
            cells = {run: cell_values(run, suite, k) for run in MODELS}
            if any(cell is None for cell in cells.values()):
                continue
            common = set.intersection(*(set(cell) for cell in cells.values()))
            for table in sorted(common):
                for run, cell in cells.items():
                    kind, dataset, value = cell[table]
                    rows.append({"suite": suite, "k": k, "table": table, "dataset": dataset,
                                 "kind": kind, "run": run, "value": value})
    return pd.DataFrame(rows)


def metric_of(kind: str) -> str:
    return dict((k, m) for k, m, _ in KINDS)[kind]


def differences(tables: pd.DataFrame) -> pd.DataFrame:
    """Paired difference of each full-finetune run from LoRA, pooled over k."""

    rng = np.random.default_rng(SEED)
    wide = tables.pivot_table(index=["suite", "k", "kind", "dataset", "table"], columns="run",
                              values="value").reset_index()
    out = []
    for (suite, kind), group in wide.groupby(["suite", "kind"]):
        metric = metric_of(kind)
        for run in MODELS:
            if run == REFERENCE:
                continue
            diff = [contrast(metric, c, r) for c, r in zip(group[run], group[REFERENCE])]
            per_dataset = group.assign(diff=diff).groupby("dataset")["diff"].mean().to_numpy()
            boot = rng.choice(per_dataset, (REPLICATES, len(per_dataset)), replace=True).mean(axis=1)
            out.append({"suite": suite, "kind": kind, "metric": metric, "run": run,
                        "reference_mean": float(group.groupby("dataset")[REFERENCE].mean().mean()),
                        "candidate_mean": float(group.groupby("dataset")[run].mean().mean()),
                        "difference": float(per_dataset.mean()),
                        "lo": float(np.quantile(boot, 0.025)), "hi": float(np.quantile(boot, 0.975)),
                        "datasets": len(per_dataset), "tables": int(group.table.nunique()),
                        "shots": "/".join(str(k) for k in sorted(group.k.unique()))})
    return pd.DataFrame(out)


def plot(tables: pd.DataFrame) -> None:
    paper_fonts()
    # Each dataset has one unit of weight, as in the aggregation summaries.
    means = (tables.groupby(["suite", "kind", "k", "run", "dataset"]).value.mean()
             .groupby(["suite", "kind", "k", "run"]).mean().reset_index())
    # Legend: strongest at k=4 on the first reported panel (BeyondArena ROC AUC).
    first = means[(means.suite == "beyondarena") & (means.kind == "binary") & (means.k == 4)]
    order = strongest_first(dict(zip(first.run, first.value)))
    order += [run for run in MODELS if run not in order]
    fig, axes = plt.subplots(2, len(SUITES), figsize=text_size(3.6), sharex=True)
    handles = {}
    for col, (suite, (title, _)) in enumerate(SUITES.items()):
        for row, (kind, _, ylabel) in enumerate(KINDS):
            ax = axes[row, col]
            part = means[(means.suite == suite) & (means.kind == kind)]
            for run in order:
                line = part[part.run == run].sort_values("k")
                if line.empty:
                    continue
                name, colour = MODELS[run]
                width = 2.0 if run == REFERENCE else 1.3
                (handles[run],) = ax.plot(line.k, line.value, marker="o", markersize=3,
                                          linewidth=width, color=colour, label=name)
            ax.set_xscale("log", base=2)
            ax.set_xticks(SHOTS)
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.grid(True, color="#dddddd", linewidth=0.5)
            if row == 0:
                ax.set_title(title)
            if row == len(KINDS) - 1:
                ax.set_xlabel("Number of labeled examples")
            if col == 0:
                ax.set_ylabel(ylabel)
    fig.legend([handles[r] for r in order if r in handles], [MODELS[r][0] for r in order if r in handles],
               loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(OUT.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


def latex_table(diff: pd.DataFrame) -> str:
    """A booktabs table: mean metric per run, and the paired difference from LoRA."""

    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Suite & Metric & LoRA & Full FT (2e-6) & Full FT (5e-6) \\", r"\midrule"]
    for suite, (title, _) in SUITES.items():
        for kind, metric, label in KINDS:
            part = diff[(diff.suite == suite) & (diff.kind == kind)].set_index("run")
            if part.empty:
                continue
            cells = [f"{part.reference_mean.iloc[0]:.3f}"]
            for run in list(MODELS)[1:]:
                r = part.loc[run]
                sign = -1.0 if metric == "log_loss" else 1.0  # back to the raw metric direction
                d, lo, hi = sign * r.difference, sign * r.lo, sign * r.hi
                lo, hi = min(lo, hi), max(lo, hi)
                cells.append(f"{r.candidate_mean:.3f} {{\\scriptsize ({d:+.3f} [{lo:+.3f}, {hi:+.3f}])}}")
            arrow = r"$\downarrow$" if metric == "log_loss" else r"$\uparrow$"
            lines.append(f"{title} & {label} {arrow} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    tables = paired_tables()
    diff = differences(tables)
    tables.to_csv(Path(f"{OUT.with_suffix('')}-tables.csv"), index=False)
    diff.to_csv(OUT.with_suffix(".csv"), index=False)
    Path(f"{OUT.with_suffix('')}-table.tex").write_text(latex_table(diff))
    plot(tables)
    OUT.with_suffix(".caption.txt").write_text(
        "LoRA against full finetuning for Qwen3.5-2B on classification. The three runs train on the "
        "256k-table k-mix-128 corpus with the same schedule. LoRA trains a rank-16 adapter at a "
        "learning rate of 5e-5; the full-finetune runs train all weights at 2e-6 and 5e-6. All cells "
        f"use the checkpoint at step {STEP} and the real-target shared-support renders at the 64k "
        "prompt budget (8 support draws up to k=32, 4 at k=64 and k=128). Top row: ROC AUC on the "
        "binary tables. Bottom row: log loss on the multiclass tables (lower is better). Each point is "
        "the mean over datasets of the mean over the tables of a dataset. "
        "Each cell uses the tables that all three runs scored. In the table, each entry gives the mean "
        "over datasets, pooled over k, and the paired difference from LoRA with a 95% bootstrap "
        f"interval over datasets ({REPLICATES} replicates).\n"
    )
    print(diff.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
