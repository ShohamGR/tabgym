from types import SimpleNamespace
import json

import pandas as pd
import pytest

from tabgym.data.splits import (
    CatalogEntry,
    DatasetCatalog,
    DatasetEligibilityConfig,
    FrozenCatalogSplitJobConfig,
    SplitPolicy,
    build_dataset_catalog,
    build_table_split,
    run_frozen_catalog_split_job,
)
from tabgym.core.artifacts import write_json_atomic
from tabgym.core.manifests import TableSplitManifest
from tabgym.core.targets import TaskType
from tabgym.registry.objects import SupervisedTask


def _id(name):
    return SimpleNamespace(name=name)


def _dataset(task, rows=100, features=3, classes=2):
    if task == SupervisedTask.REGRESSION:
        target = pd.Series(range(rows), dtype=float, name="target")
    else:
        target = pd.Series(
            [f"class-{index % classes}" for index in range(rows)], name="target"
        )
    return SimpleNamespace(
        x=pd.DataFrame({f"x-{index}": range(rows) for index in range(features)}),
        y=target,
        task_type=task,
    )


def test_catalog_records_eligibility_and_load_failures():
    datasets = {
        "cls": _dataset(SupervisedTask.BINARY),
        "reg": _dataset(SupervisedTask.REGRESSION),
        "wide": _dataset(SupervisedTask.BINARY, features=8),
    }

    def load(dataset_id):
        if dataset_id.name == "broken":
            raise RuntimeError("network detail must not enter stable identity")
        return datasets[dataset_id.name]

    diagnostics = []
    catalog = build_dataset_catalog(
        [_id("cls"), _id("reg"), _id("wide"), _id("broken"), _id("X_IMAGE_Y")],
        DatasetEligibilityConfig(max_features=4, min_class_rows=40), downloader=load,
        diagnostic_sink=diagnostics,
    )
    by_id = {entry.table_id: entry for entry in catalog.entries}
    assert by_id["cls"].eligible
    assert by_id["reg"].task_type == TaskType.REGRESSION
    assert by_id["wide"].exclusion_reason == "too_many_features"
    assert by_id["wide"].class_counts
    assert by_id["cls"].benchmark_tier == "primary"
    assert by_id["cls"].classification_kind == "binary"
    assert by_id["broken"].exclusion_reason == "load_error:RuntimeError"
    assert by_id["X_IMAGE_Y"].exclusion_reason == "excluded_name_pattern"
    assert DatasetCatalog.from_dict(catalog.to_dict()) == catalog
    assert diagnostics == [{
        "table_id": "broken", "error_type": "RuntimeError",
        "error_message": "network detail must not enter stable identity",
    }]


def test_catalog_preflight_excludes_oversized_table_without_downloading():
    downloaded = []
    diagnostics = []
    catalog = build_dataset_catalog(
        [_id("REG_TOO_LARGE")],
        DatasetEligibilityConfig(max_rows=100),
        downloader=lambda dataset_id: downloaded.append(dataset_id),
        shape_preflight=lambda dataset_id: (101, 4),
        diagnostic_sink=diagnostics,
    )
    entry = catalog.entries[0]
    assert downloaded == []
    assert diagnostics == []
    assert entry.task_type == TaskType.REGRESSION
    assert entry.row_count == 101
    assert entry.feature_count == 4
    assert entry.exclusion_reason == "preflight:too_many_rows"


def test_catalog_separates_primary_challenge_and_out_of_scope_classification():
    datasets = {
        "primary": _dataset(SupervisedTask.MULTICLASS, rows=320, classes=5),
        "many": _dataset(SupervisedTask.MULTICLASS, rows=420, classes=6),
        "sparse": _dataset(SupervisedTask.MULTICLASS, rows=300, classes=3),
    }
    datasets["sparse"].y.iloc[:240] = "class-0"
    catalog = build_dataset_catalog(
        [_id(name) for name in datasets], DatasetEligibilityConfig(min_class_rows=20),
        downloader=lambda dataset_id: datasets[dataset_id.name],
    )
    by_id = {entry.table_id: entry for entry in catalog.entries}
    assert by_id["primary"].eligible
    assert by_id["many"].benchmark_tier == "challenge"
    assert by_id["many"].exclusion_reason == "challenge:class_count"
    assert not by_id["many"].eligible


def _catalog():
    entries = []
    for task, prefix in ((TaskType.CLASSIFICATION, "cls"), (TaskType.REGRESSION, "reg")):
        for index in range(5):
            metadata = ({
                "benchmark_tier": "primary", "class_counts": (("no", 50), ("yes", 50)),
                "min_class_count": 50, "min_class_prevalence": 0.5,
                "classification_kind": "binary", "is_imbalanced": False,
            } if task == TaskType.CLASSIFICATION else {"benchmark_tier": "primary"})
            entries.append(CatalogEntry(
                table_id=f"{prefix}-{index}", source_family_id=f"{prefix}-family-{index}",
                task_type=task, row_count=100, feature_count=3,
                class_count=2 if task == TaskType.CLASSIFICATION else None,
                eligible=True, **metadata,
            ))
    entries.append(CatalogEntry(
        "cls-alias", "cls-family-0", TaskType.CLASSIFICATION, 100, 3, 2, True,
        benchmark_tier="primary", class_counts=(("no", 50), ("yes", 50)),
        min_class_count=50, min_class_prevalence=0.5,
        classification_kind="binary", is_imbalanced=False,
    ))
    entries.append(CatalogEntry(
        "broken", "broken", None, None, None, None, False, "load_error:ValueError"
    ))
    return DatasetCatalog(tuple(entries), "eligibility-1")


def test_split_is_deterministic_stratified_and_family_safe():
    policy = SplitPolicy(("cls-0", "reg-0"), validation_families_per_task=1, seed=9)
    first = build_table_split(_catalog(), policy)
    second = build_table_split(_catalog(), policy)
    assert first == second
    by_id = {record.table_id: record for record in first.records}
    assert by_id["cls-0"].split == by_id["cls-alias"].split == "evaluation"
    assert by_id["reg-0"].split == "evaluation"
    assert by_id["broken"].split == "excluded"
    for task in TaskType:
        assert any(record.split == "train" and record.task_type == task for record in first.records)
        assert any(record.split == "validation" and record.task_type == task for record in first.records)


def test_split_withholds_test_suite_families_from_train_and_validation(monkeypatch):
    import tabgym.data.contamination as contamination

    # "cls-1" is an ordinary eligible table; pretend a test suite evaluates it. Its
    # alias "cls-alias" shares cls-family-0 with the evaluation table cls-0, which
    # must keep its evaluation assignment rather than becoming excluded.
    monkeypatch.setattr(
        contamination, "held_out_reasons",
        lambda suites=(): {"cls-1": "test_suite:tabarena", "cls-alias": "test_suite:tabarena"},
    )
    monkeypatch.setattr(contamination, "held_out_table_ids", lambda suites=(): ("cls-1",))
    policy = SplitPolicy(
        ("cls-0", "reg-0"), validation_families_per_task=1, seed=9,
        held_out_suites=("tabarena",),
    )
    split = build_table_split(_catalog(), policy)
    by_id = {record.table_id: record for record in split.records}
    assert by_id["cls-1"].split == "excluded"
    assert by_id["cls-1"].exclusion_reason == "test_suite:tabarena"
    # Evaluation membership wins over the held-out rule.
    assert by_id["cls-alias"].split == "evaluation"
    # The withheld family must not reappear anywhere trainable.
    assert not any(
        record.source_family_id == "cls-family-1" and record.split in {"train", "validation"}
        for record in split.records
    )


def test_split_policy_rejects_unknown_held_out_suite():
    with pytest.raises(ValueError, match="unknown test suites"):
        SplitPolicy(("cls-0",), held_out_suites=("not-a-suite",)).validate()


def test_split_rejects_unknown_or_ineligible_evaluation_table():
    with pytest.raises(ValueError, match="absent"):
        build_table_split(_catalog(), SplitPolicy(("missing",)))
    with pytest.raises(ValueError, match="ineligible"):
        build_table_split(_catalog(), SplitPolicy(("broken",)))


def test_split_rejects_family_that_mixes_task_types():
    catalog = _catalog()
    entries = list(catalog.entries) + [CatalogEntry(
        "mixed", "cls-family-1", TaskType.REGRESSION, 100, 3, None, True,
        benchmark_tier="primary",
    )]
    with pytest.raises(ValueError, match="mix task types"):
        build_table_split(
            DatasetCatalog(tuple(entries), "eligibility-1"),
            SplitPolicy(("cls-0", "reg-0")),
        )


def test_frozen_catalog_split_reuses_reviewed_catalog_without_loading_data(tmp_path):
    catalog = _catalog()
    catalog_path = tmp_path / "catalog.json"
    split_path = tmp_path / "split.json"
    write_json_atomic(catalog_path, catalog.to_dict())
    config = FrozenCatalogSplitJobConfig(
        catalog_path=str(catalog_path), catalog_id=catalog.catalog_id,
        output_path=str(split_path),
        split_policy=SplitPolicy(("cls-0", "reg-0"), validation_families_per_task=1, seed=9),
    )
    first = run_frozen_catalog_split_job(config)
    second = run_frozen_catalog_split_job(config)
    assert first == second == TableSplitManifest.from_dict(
        json.loads(split_path.read_text())
    )
