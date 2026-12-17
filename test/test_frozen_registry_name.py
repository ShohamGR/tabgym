"""The TabSTAR name stays only in frozen data keys."""
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# File -> the substrings that may hold the name. Trained corpora and finished
# runs hold these ids, so a rename changes the identity of old results.
ALLOWED = {
    "icllm/data/registry_source.py": ['SOURCE = "tabstar-registry"', 'f"tabstar-{name}"', "frozen data keys"],
    "test/test_registry_source.py": ['"tabstar-'],
    "test/test_frozen_registry_name.py": [""],
    "test/test_export_repo.py": [""],
}
# History documents, frozen result snapshots, the lockfile and the score files
# of the published TabSTAR model as a baseline row.
SKIPPED_PREFIXES = ("results/", "docs/", "uv.lock", "export/")
SKIPPED_SUFFIXES = ("/tabstar.csv",)


def test_tabstar_name_only_in_frozen_keys():
    out = subprocess.run(["git", "grep", "-n", "-i", "-I", "tabstar"], cwd=REPO,
                         capture_output=True, text=True).stdout
    bad = []
    for line in out.splitlines():
        path, _, text = line.split(":", 2)
        if path.startswith(SKIPPED_PREFIXES) or path.endswith(SKIPPED_SUFFIXES):
            continue
        if not any(allowed in text for allowed in ALLOWED.get(path, [])):
            bad.append(line[:160])
    assert not bad, "\n".join(bad)


def test_no_tracked_path_holds_the_name_outside_history():
    out = subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True).stdout
    bad = [p for p in out.splitlines() if "tabstar" in p.lower()
           and not p.startswith(SKIPPED_PREFIXES) and not p.endswith(SKIPPED_SUFFIXES)]
    assert not bad, bad
