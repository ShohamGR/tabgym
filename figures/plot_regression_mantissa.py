"""Why the mantissa answer format failed for regression.

The untrained Qwen3.5 9B chat model scored the same regression queries under
four answer formats: the raw value with five digits (plain), the z-score in
support units, the 100-bin index, and the mantissa (``d.dde+dd``). All four use
the sampled-median readout (16 samples). The figure has one panel: the share of
tables whose normalized RMSE is more than 10, for each k, over the tables that
every format scored at that k.

    python figures/plot_regression_mantissa.py [--output PATH]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from figures.figure_paths import output_path  # noqa: E402
from figures.paper_style import column_size, paper_fonts  # noqa: E402
from icllm.evaluation.table_scales import table_scales  # noqa: E402

NAME = "regression-mantissa-tail.png"
RESULTS = Path(__file__).resolve().parents[1] / "results" / "episode-llm"
SUITES = ("beyondarena", "strable", "multabench")
SHOTS = (4, 8, 16, 32)
RANK_K = 4
ARMS = {
    "median": ("Plain digits", "tab:gray"),
    "zscore": ("z-score", "tab:green"),
    "bins100": ("100 bins", "tab:blue"),
    "mantissa": ("Mantissa", "tab:red"),
}
BLOWUP = 10.0
GRID = "#e5e5e5"

CAPTION = (
    "Why the mantissa answer format failed. The untrained Qwen3.5 9B (chat) scored the same "
    "regression queries of BeyondArena, STRABLE and MulTaBench under four answer formats: the "
    "raw value (plain digits), the z-score in support units, the index of 100 bins, and the "
    "mantissa with three significant digits and an explicit exponent. Every format uses the "
    "median of 16 samples. The plot shows the share of tables whose normalized RMSE is more "
    "than 10 (RMSE divided by the IQR of the task's training targets), over the {tables} "
    "tables that every format scored at each k. One such table controls a mean over tables, "
    "so the mantissa format was dropped before training."
)


def load(arm: str, k: int) -> list[dict] | None:
    rows = []
    for suite in SUITES:
        path = RESULTS / f"{suite}-{arm}-real-target-budget64k-k{k}-qwen3.5-9b-chat-untrained-regression.json"
        if not path.exists():
            continue
        rows += [r for r in json.loads(path.read_text())["predictions"]
                 if r.get("prediction") is not None]
    return rows or None


def table_errors(rows: list[dict], scales: dict[str, float]) -> dict[str, np.ndarray]:
    tables = collections.defaultdict(list)
    for row in rows:
        if row["table_id"] in scales:
            tables[row["table_id"]].append((row["prediction"] - row["gold"]) / scales[row["table_id"]])
    return {t: np.asarray(v) for t, v in tables.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    paper_fonts()
    scales = table_scales()
    errors = {}  # (arm, k) -> {table: errors}
    for arm in ARMS:
        for k in SHOTS:
            rows = load(arm, k)
            if rows is not None:
                errors[arm, k] = table_errors(rows, scales)

    share, counts = {arm: {} for arm in ARMS}, {}
    for k in SHOTS:
        if any((arm, k) not in errors for arm in ARMS):
            continue
        common = set.intersection(*(set(errors[arm, k]) for arm in ARMS))
        counts[k] = len(common)
        for arm in ARMS:
            nrmse = np.array([np.sqrt(np.mean(np.square(errors[arm, k][t]))) for t in common])
            share[arm][k] = (float(np.mean(nrmse > BLOWUP)), float(np.mean(nrmse)))
    # Strongest first at k=4: fewer exploded tables, then lower mean nRMSE, then label.
    order = sorted(ARMS, key=lambda arm: (*share[arm][RANK_K], ARMS[arm][0]))

    fig, ax = plt.subplots(figsize=column_size(2.1))
    shots = sorted(counts)
    # The z-score and bin lines both lie at 0: draw the z-score dashed and on top.
    lines = {}
    for arm in reversed(order):
        (lines[arm],) = ax.plot(shots, [100 * share[arm][k][0] for k in shots], marker="o",
                                ms=3, color=ARMS[arm][1], lw=1.2,
                                ls="--" if arm == "zscore" else "-", label=ARMS[arm][0])
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots, [str(k) for k in shots])
    ax.minorticks_off()
    ax.set_xlabel("Number of labeled rows (k)")
    ax.set_ylabel(f"Tables with nRMSE > {BLOWUP:g} (%)")
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend([lines[arm] for arm in order], [ARMS[arm][0] for arm in order],
              loc="upper right", frameon=False)
    fig.tight_layout()
    out = output_path(args.output, NAME)
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".pdf"))
    tables = ", ".join(f"{counts[k]} (k={k})" for k in shots)
    out.with_suffix(".caption.txt").write_text(CAPTION.format(tables=tables) + "\n")
    for arm in order:
        print(arm, {k: (round(share[arm][k][0], 3), share[arm][k][1]) for k in shots})
    print(out)


if __name__ == "__main__":
    main()
