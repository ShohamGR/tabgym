from os.path import join
from typing import List

from pandas import DataFrame, read_csv

from tabgym.registry.all_datasets import TabularDatasetID, ALL_DATASETS


def only_cls(datasets: List[TabularDatasetID]) -> List[TabularDatasetID]:
    return [d for d in datasets if not d.name.startswith("REG_")]

def only_reg(datasets: List[TabularDatasetID]) -> List[TabularDatasetID]:
    return [d for d in datasets if d.name.startswith("REG_")]


def dataset_from_name(name: str) -> TabularDatasetID:
    if not isinstance(name, str):
        raise TypeError(f"Expected string argument, got {type(name)}")
    for dataset in ALL_DATASETS:
        if dataset.name == name:
            return dataset
    raise ValueError(f"Dataset ID: {name} not found in any known datasets.")


def load_csv(dir_path: str, filename: str) -> DataFrame:
    full_path = join(dir_path, filename)
    df = read_csv(full_path)
    return df
