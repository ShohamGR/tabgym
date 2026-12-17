"""Write the data file of the leaderboard on the project page.

    python docs/build_leaderboard.py

The script reads `results/leaderboard/elo.csv` and writes
`docs/static/data/leaderboard.js`. It uses only the standard library.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "results" / "leaderboard" / "elo.csv"
OUTPUT = ROOT / "docs" / "static" / "data" / "leaderboard.js"
#: Groups of the CSV that the page does not show.
HIDDEN_GROUPS = {"Full training split"}


def main() -> None:
    with SOURCE.open(newline="") as handle:
        rows = [
            {"model": row["model"], "group": row["group"], "kind": row["table_type"], "task": row["task"],
             "k": int(row["shots"]), "elo": int(row["elo"])}
            for row in csv.DictReader(handle)
            if row["group"] not in HIDDEN_GROUPS
        ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("window.LEADERBOARD = " + json.dumps(rows, separators=(",", ":")) + ";\n")
    print(f"{len(rows)} ratings -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
