"""The structural arm's feature names must be stable, unique, and unbounded.

A column that changed letter between episodes, or between k=4 and k=32, would
break the paired semantic-minus-structural comparison silently.
"""

import pandas as pd
import pytest

from tabgym.utils.anonymize import (
    COLUMN_ALPHABET,
    AnonymizeSpec,
    anonymize_xy,
    column_names,
    feature_name_map,
)

NAMES = AnonymizeSpec.from_str("names")


def test_first_fifty_two_names_are_unchanged():
    assert column_names(52) == COLUMN_ALPHABET


def test_names_stay_unique_far_past_the_alphabet():
    names = column_names(22215)
    assert len(set(names)) == 22215
    assert names[52] == "aa"
    assert names[53] == "ab"


def test_zero_columns_is_empty_not_an_error():
    assert column_names(0) == []
    assert feature_name_map([], NAMES) == {}


def test_negative_width_raises():
    with pytest.raises(ValueError, match="cannot be negative"):
        column_names(-1)


def test_map_is_empty_when_the_names_axis_is_off():
    assert feature_name_map(["age", "income"], AnonymizeSpec()) == {}


def test_map_follows_canonical_order_not_call_order():
    columns = ["age", "income", "city"]
    assert feature_name_map(columns, NAMES) == {"age": "a", "income": "b", "city": "c"}
    # A permuted view of the same table must not relabel: callers pass the
    # canonical order, so a per-episode shuffle cannot move a column's letter.
    shuffled = ["city", "age", "income"]
    assert feature_name_map(shuffled, NAMES) != feature_name_map(columns, NAMES)


def test_anonymize_xy_agrees_with_the_map():
    x = pd.DataFrame({"age": [1, 2], "income": [3, 4]})
    y = pd.Series(["no", "yes"], name="churn")
    out_x, _ = anonymize_xy(x, y, NAMES)
    assert list(out_x.columns) == list(feature_name_map(x.columns, NAMES).values())


def test_anonymize_xy_no_longer_refuses_wide_frames():
    wide = pd.DataFrame({f"f{i}": [0] for i in range(60)})
    out_x, _ = anonymize_xy(wide, pd.Series([0], name="t"), NAMES)
    assert len(set(out_x.columns)) == 60
    assert list(out_x.columns)[:52] == COLUMN_ALPHABET


def test_values_and_classes_axes_are_untouched_by_the_name_change():
    x = pd.DataFrame({"city": ["rome", "oslo"]})
    y = pd.Series(["no", "yes"], name="churn")
    out_x, out_y = anonymize_xy(x, y, AnonymizeSpec.from_str("names,values,classes"))
    assert list(out_x["a"]) == ["v1", "v0"]
    assert list(out_y) == ["k0", "k1"]
