"""The standalone prompt writer gives the text of `tabgym.prompting.render`."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabgym.data.source_episodes import SourceEpisode
from tabgym.data.tables import NormalizedTable
from tabgym.prompting.render import RenderingConfig, render_training_example
from tabgym.core.targets import TaskType, regression_reference, render_numeric

_SPEC = importlib.util.spec_from_file_location(
    "tg_standalone_render", Path(__file__).resolve().parents[1] / "tools" / "tg_standalone_render.py"
)
tg = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = tg
_SPEC.loader.exec_module(tg)

CONFIGS = {
    "classification": RenderingConfig(template_version="tabgym-natural-v2", max_prompt_tokens=None),
    "regression": RenderingConfig(
        template_version="tabgym-natural-v2", max_prompt_tokens=None, numeric_significant_digits=5,
        numeric_notation="positional", target_transform="bins100",
    ),
}


def _frame(rows: int) -> pd.DataFrame:
    rng = np.random.RandomState(0)
    return pd.DataFrame({
        "count": rng.randint(-5, 2_000_000, rows),
        "ratio": rng.randn(rows) * 10.0 ** rng.randint(-7, 9, rows),
        "gap": np.where(rng.rand(rows) < 0.3, np.nan, rng.rand(rows) * 1234567.0),
        "flag": rng.rand(rows) < 0.5,
        "text": [f'line "{i}"\r\nnext\ttab é ' + "x" * (i * 37 % 600) for i in range(rows)],
        "maybe": [None if i % 4 == 0 else f"v{i % 3}" for i in range(rows)],
        "when": pd.date_range("2024-01-01", periods=rows, freq="37h"),
        "inf": np.where(np.arange(rows) % 9 == 0, np.inf, 1.5),
    }, index=[f"r{i}" for i in range(rows)])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_standalone_prompt_equals_repo_prompt(task):
    rows = 40
    features = _frame(rows)
    rng = np.random.RandomState(1)
    if task == "classification":
        target = pd.Series([["no", "yes", 'may "be"'][i % 3] for i in range(rows)], index=features.index, name="target")
    else:
        target = pd.Series(np.round(rng.randn(rows) * 50, 2), index=features.index, name="target")
        target.iloc[5] = float(np.median(target.iloc[:12]))
    table = NormalizedTable(
        table_id="t", source_family_id="t", task_type=TaskType(task), features=features, target=target,
        row_ids=tuple(features.index), target_name="target", task_description=tg.TASK_DESCRIPTION,
    )
    columns = list(features.columns)
    rng.shuffle(columns)
    support, query = list(features.index[:12]), features.index[20]
    common = dict(
        split_manifest_id="split-test", table_id="t", source_family_id="t", task_type=table.task_type,
        support_row_ids=support, query_row_id=query, feature_ids=columns, episode_seed=0,
    )
    symbols = None
    if task == "classification":
        symbols = dict(zip(table.class_choices, ["B", "C", "A"]))
        episode = SourceEpisode.build(
            **common, query_target=str(target.loc[query]), target_protocol_id="classification-v1",
            class_choices=list(table.class_choices), label_to_symbol=list(symbols.items()),
            support_targets=[str(target.loc[row]) for row in support],
        )
    else:
        reference = regression_reference([float(target.loc[row]) for row in support])
        episode = SourceEpisode.build(
            **common, query_target=render_numeric(float(target.loc[query])), target_protocol_id="numeric-v1",
            regression_scale=reference.scale, regression_fallback=reference.median,
            support_targets=[render_numeric(float(target.loc[row])) for row in support],
        )
    expected = render_training_example(table, episode, CONFIGS[task])

    context = tg.make_context(
        features.loc[support], target.loc[support], task=task, target_name="target",
        classes=table.class_choices or None, columns=columns, symbols=symbols,
    )
    prompt = context.query_prompt({column: features[column].loc[query] for column in columns})
    assert prompt == expected.prompt
    assert prompt.startswith(context.prefix)
    assert " " + context.answer(target.loc[query]) == expected.direct_completion


def test_seed_sets_columns_and_letters():
    features = _frame(8)
    target = ["a", "b"] * 4
    first = tg.make_context(features, target, task="classification", target_name="y", seed=3)
    again = tg.make_context(features, target, task="classification", target_name="y", seed=3)
    assert first == again
    assert sorted(first.columns) == sorted(features.columns)
    assert sorted(first.symbols.values()) == ["A", "B"]
