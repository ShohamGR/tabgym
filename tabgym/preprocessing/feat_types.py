from dataclasses import dataclass, field
from typing import Optional, Set

import pandas as pd
from pandas import DataFrame, Series
from pandas.core.dtypes.common import is_datetime64_any_dtype, is_numeric_dtype, is_object_dtype, is_bool_dtype

from tabgym.preprocessing.detection import is_mostly_numerical, is_numeric
from tabgym.preprocessing.nulls import convert_numeric_with_missing, get_valid_values, MISSING_VALUE

pd.set_option('future.no_silent_downcasting', True)


MIN_TEXT_UNIQUE_RATIO = 0.8
MIN_TEXT_UNIQUE_FREQUENCY = 100


def transform_feature_types(x: DataFrame, numerical_features: Set[str]) -> DataFrame:
    new_x = {}
    for col in x.columns:
        if col in numerical_features:
            new_x[col] = convert_series_to_numeric(s=x[col])
        else:
            new_x[col] = convert_series_to_textual(s=x[col])
    new_x = pd.DataFrame(new_x, index=x.index)
    ordered_x = new_x[x.columns]
    return ordered_x


def detect_numerical_features(x: DataFrame) -> Set[str]:
    return {col for col in x.columns if is_numerical_feature(s=x[col])}


def is_numerical_feature(s: Series) -> bool:
    if is_datetime64_any_dtype(s.dtype):
        raise TypeError("At this point, dates should have already been transformed.")
    elif len(get_valid_values(s)) == 0:
        return False
    elif is_numeric_dtype(s.dtype) or is_mostly_numerical(s=s):
        return True
    elif is_object_dtype(s.dtype) or is_bool_dtype(s.dtype) or isinstance(s.dtype, pd.CategoricalDtype):
        return False
    else:
        raise ValueError(f"Unsupported dtype {s.dtype} for series {s.name}")


def convert_series_to_numeric(s: Series, missing_value: Optional[str] = None) -> Series:
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    non_numeric_indices = [not is_numeric(f) for f in s]
    if not any(non_numeric_indices):
        return s.astype(float)
    if missing_value is None:
        unique_non_numeric = s[non_numeric_indices].unique()
        if len(unique_non_numeric) != 1:
            raise ValueError(f"Missing values detected are {unique_non_numeric}. Should be only one!")
        missing_value = unique_non_numeric[0]
    return convert_numeric_with_missing(s=s, missing_value=missing_value)


def convert_series_to_textual(s: Series):
    return s.astype(object).fillna(MISSING_VALUE).astype(str)


@dataclass
class SemanticFeatureTypes:
    categorical_features: Set[str] = field(default_factory=set)
    text_features: Set[str] = field(default_factory=set)

def classify_semantic_features(x: DataFrame, numerical_features: Set[str]) -> SemanticFeatureTypes:
    string_feat_types = SemanticFeatureTypes()
    for col in x.columns:
        if col in numerical_features:
            continue
        if _is_text_feature(s=x[col]):
            string_feat_types.text_features.add(col)
        else:
            string_feat_types.categorical_features.add(col)
    return string_feat_types

def _is_text_feature(s: Series) -> bool:
    values = get_valid_values(s)
    if not values:
        return False
    n_unique = len(set(values))
    if n_unique >= MIN_TEXT_UNIQUE_FREQUENCY:
        return True
    unique_ratio = n_unique / len(values)
    return unique_ratio >= MIN_TEXT_UNIQUE_RATIO