"""Guards on the test-suite contamination blocklist.

These check the blocklist's internal consistency and its agreement with the
registry. They deliberately do not assert a fixed count of held-out tables, so
adding a registered table does not break the suite; the frozen-split guard in
``test_corpus_splits.py`` covers the behavioural contract.
"""

import pytest

from tabgym.data.contamination import (
    LLMTABBENCH_REAL_DATASETS,
    STRABLE_REGISTRY_MATCHES,
    TEST_SUITES,
    held_out_reasons,
    held_out_table_ids,
    llmtabbench_excluded_table_ids,
    multabench_excluded_table_ids,
    strable_excluded_table_ids,
    tabarena_excluded_table_ids,
)
from tabgym.utils.datasets import dataset_from_name


def _registry_names() -> set[str]:
    from tabgym.registry.all_datasets import ALL_DATASETS

    return {dataset.name for dataset in ALL_DATASETS}


def test_upstream_inventory_matches_the_pinned_benchmark():
    # LLMTabBench publishes 24 established plus eight post-2025 real datasets.
    assert len(LLMTABBENCH_REAL_DATASETS) == 32
    names = [dataset.name for dataset in LLMTABBENCH_REAL_DATASETS]
    assert len(set(names)) == len(names)


def test_every_upstream_dataset_records_a_reviewed_decision():
    for dataset in LLMTABBENCH_REAL_DATASETS:
        # A dataset with no registered equivalent still has to say why.
        assert dataset.note, f"{dataset.name} has no reviewed rationale"


def test_excluded_tables_all_exist_in_the_registry():
    registry = _registry_names()
    unknown = sorted(set(llmtabbench_excluded_table_ids()) - registry)
    assert unknown == [], f"blocklist names tables outside the registry: {unknown}"


def test_held_out_union_covers_both_suites():
    held = set(held_out_table_ids())
    assert set(tabarena_excluded_table_ids()) <= held
    assert set(llmtabbench_excluded_table_ids()) <= held


def test_every_held_out_table_carries_an_auditable_reason():
    reasons = held_out_reasons()
    assert set(reasons) == set(held_out_table_ids())
    for table_id, reason in reasons.items():
        assert reason.startswith("test_suite:"), f"{table_id}: {reason}"


def test_unknown_suite_is_rejected():
    with pytest.raises(ValueError, match="unknown test suites"):
        held_out_table_ids(("imaginary",))



def test_new_suites_are_held_out():
    assert set(TEST_SUITES) >= {"strable", "multabench"}
    held = set(held_out_table_ids(("strable", "multabench")))
    assert held == set(strable_excluded_table_ids()) | set(multabench_excluded_table_ids())
    assert held


def test_multabench_blocklist_is_the_registry_ids_from_metadata():
    # metadata.json's dataset_id carries a "_TEXT_" infix ("BIN_TEXT_..."),
    # MulTaBench's own text-vs-image modality marker, not the registry's name;
    # the resolver strips it to reach the actual registered table.
    ids = multabench_excluded_table_ids()
    assert "BIN_PROFESSIONAL_FAKE_JOB_POSTING" in ids
    for table_id in ids:
        dataset_from_name(table_id)  # every blocked id is a real registry table


def test_strable_matches_resolve_in_the_registry():
    for folder, tables in STRABLE_REGISTRY_MATCHES.items():
        assert tables, folder
        for table_id in tables:
            dataset_from_name(table_id)


def test_reasons_name_the_suite():
    reasons = held_out_reasons(("strable", "multabench"))
    assert any(r.startswith("test_suite:strable:") for r in reasons.values())
    assert any(r.startswith("test_suite:multabench:") for r in reasons.values())


def test_multabench_image_suite_is_held_out_and_resolves_image_infix():
    from tabgym.data.contamination import multabench_image_exclusion_reasons

    assert "multabench-image" in TEST_SUITES
    reasons = multabench_image_exclusion_reasons()
    assert all(not k.startswith(("BIN_IMAGE_", "MUL_IMAGE_", "REG_IMAGE_")) for k in reasons)
    held_out_table_ids(suites=("multabench-image",))  # does not raise


def test_multabench_image_exclusions_resolve_both_id_forms(monkeypatch):
    import tabgym.utils.datasets as datasets
    from tabgym.data.contamination import multabench_image_exclusion_reasons

    known = {"MUL_CBIS_DDSM", "MUL_BREAST_CANCER_CBIS_DDSM"}  # enum-name form, metadata form

    def fake_lookup(name):
        if name not in known:
            raise ValueError(name)
        return name

    monkeypatch.setattr(datasets, "dataset_from_name", fake_lookup)
    reasons = multabench_image_exclusion_reasons()
    assert reasons == {
        "MUL_CBIS_DDSM": "multabench-cbis-ddsm",
        "MUL_BREAST_CANCER_CBIS_DDSM": "multabench-cbis-ddsm",
    }
    assert "MUL_CHEXPERT" not in reasons
