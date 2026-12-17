from types import SimpleNamespace

import pandas as pd
import pytest

from tabgym.core.artifacts import write_json_atomic
from tabgym.data.pipeline import (
    MaterializationJobConfig,
    build_episode_artifacts,
    run_materialization_job,
)
from tabgym.data.sampling import EpisodeSamplingConfig, EvaluationSamplingConfig
from tabgym.data.tables import load_registered_table
from tabgym.core.manifests import TableRecord, TableSplitManifest
from tabgym.prompting.render import RenderingConfig
from tabgym.core.targets import TaskType
from tabgym.registry.objects import SupervisedTask


def _manifest():
    return TableSplitManifest.build([
        TableRecord("toy-cls", "toy-family", TaskType.CLASSIFICATION, "train", 6, 2, 2),
    ], seed=0)


def _dataset():
    return SimpleNamespace(
        x=pd.DataFrame({"age": [20, 30, 40, 50, 60, 70], "city": ["A", "B"] * 3}),
        y=pd.Series(["no", "yes"] * 3, name="subscribed"),
        task_type=SupervisedTask.BINARY,
    )


def test_registered_loader_validates_frozen_manifest_shape():
    record = _manifest().records[0]
    table = load_registered_table(
        record, resolver=lambda name: name, downloader=lambda _: _dataset()
    )
    assert table.table_id == "toy-cls"
    changed = TableRecord(
        "toy-cls", "toy-family", TaskType.CLASSIFICATION, "train", 7, 2, 2
    )
    with pytest.raises(ValueError, match="shape changed"):
        load_registered_table(changed, resolver=lambda name: name, downloader=lambda _: _dataset())


def test_pipeline_builds_paired_idempotent_artifacts(tmp_path):
    record = _manifest().records[0]
    table = load_registered_table(
        record, resolver=lambda name: name, downloader=lambda _: _dataset()
    )
    config = MaterializationJobConfig(
        split_manifest_path=str(tmp_path / "split.json"), split="train",
        source_output_dir=str(tmp_path / "source"),
        rendered_output_dir=str(tmp_path / "rendered"),
        sampling=EpisodeSamplingConfig(total_episodes=5, support_size=3, global_seed=7),
        rendering=RenderingConfig(), shard_size=2,
    )
    first = build_episode_artifacts([table], _manifest(), config)
    second = build_episode_artifacts([table], _manifest(), config)
    assert second == first
    assert first[0].episode_count == first[1].example_count == 5
    assert first[1].source_episode_manifest_id == first[0].manifest_id


def test_materialization_job_loads_frozen_split_and_injected_tables(tmp_path):
    manifest = _manifest()
    split_path = tmp_path / "split.json"
    write_json_atomic(split_path, manifest.to_dict())
    table = load_registered_table(
        manifest.records[0], resolver=lambda name: name, downloader=lambda _: _dataset()
    )
    config = MaterializationJobConfig(
        split_manifest_path=str(split_path), split="train",
        source_output_dir=str(tmp_path / "source"),
        rendered_output_dir=str(tmp_path / "rendered"),
        sampling=EpisodeSamplingConfig(total_episodes=2, support_size=2),
    )
    seen = {}

    def loader(loaded_manifest, *, split):
        seen["manifest"] = loaded_manifest
        seen["split"] = split
        return [table]

    source, rendered = run_materialization_job(config, table_loader=loader)
    assert seen == {"manifest": manifest, "split": "train"}
    assert source.episode_count == rendered.example_count == 2


def test_materialization_config_parses_mixed_support_sizes():
    config = MaterializationJobConfig.from_dict({
        "split_manifest_path": "split.json",
        "split": "train",
        "source_output_dir": "source",
        "rendered_output_dir": "rendered",
        "sampling": {"total_episodes": 8, "support_sizes": [4, 8, 16, 32]},
    })

    assert config.sampling.support_sizes == (4, 8, 16, 32)
    assert config.sampling.effective_support_sizes == (4, 8, 16, 32)


def test_pipeline_materializes_fixed_balanced_evaluation_queries(tmp_path):
    manifest = TableSplitManifest.build([
        TableRecord("toy-cls", "toy-family", TaskType.CLASSIFICATION, "evaluation", 6, 2, 2),
    ], seed=0)
    table = load_registered_table(
        manifest.records[0], resolver=lambda name: name, downloader=lambda _: _dataset()
    )
    config = MaterializationJobConfig(
        split_manifest_path=str(tmp_path / "split.json"), split="evaluation",
        source_output_dir=str(tmp_path / "source"),
        rendered_output_dir=str(tmp_path / "rendered"),
        # Toy fixture: opts out of the production min_class_rows floor.
        evaluation_sampling=EvaluationSamplingConfig(
            min_class_rows=2,
            queries_per_class=2, regression_queries_per_table=2,
            support_size=2, global_seed=11,
        ),
    )
    source, rendered = build_episode_artifacts([table], manifest, config)
    assert source.episode_count == rendered.example_count == 4
    assert source.classification_count == 4
    assert source.episode_config_id == config.evaluation_sampling.config_id


def test_materialization_rejects_ambiguous_sampling_protocol(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        MaterializationJobConfig(
            split_manifest_path=str(tmp_path / "split.json"), split="evaluation",
            source_output_dir=str(tmp_path / "source"),
            rendered_output_dir=str(tmp_path / "rendered"),
            sampling=EpisodeSamplingConfig(total_episodes=2),
            evaluation_sampling=EvaluationSamplingConfig(min_class_rows=2),
        ).validate()
