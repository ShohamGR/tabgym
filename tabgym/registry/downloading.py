import os
from time import sleep
from typing import Optional
from urllib.error import HTTPError

import datasets
import kagglehub
import openml
from openml import OpenMLDataset
from openml.exceptions import OpenMLServerException
from pandas import read_csv, DataFrame

from tabgym.registry.all_datasets import OpenMLDatasetID, KaggleDatasetID, UrlDatasetID, TabularDatasetID, \
    HuggingFaceDatasetID
from tabgym.registry.curation import curate_dataset, TabularDataset
from tabgym.registry.description import get_dataset_description


def download_dataset(dataset_id: TabularDatasetID) -> TabularDataset:
    # TODO: allow the option to downsample the number of examples of the dataset
    if dataset_id.name in {d.name for d in OpenMLDatasetID}:
        return load_openml_dataset(dataset_id)
    elif dataset_id.name in {d.name for d in KaggleDatasetID}:
        return load_kaggle_dataset(dataset_id)
    elif dataset_id.name in {d.name for d in HuggingFaceDatasetID}:
        return load_huggingface_dataset(dataset_id)
    elif dataset_id.name in {d.name for d in UrlDatasetID}:
        return load_url_dataset(dataset_id)
    else:
        raise ValueError(f"Unsupported dataset ID type: {type(dataset_id)}")


def load_openml_dataset(dataset_id: OpenMLDatasetID | int, for_annotation: bool = False) -> TabularDataset:
    id_val = dataset_id.value if isinstance(dataset_id, OpenMLDatasetID) else dataset_id
    for i in range(10):
        try:
            print(f"💾 Downloading OpenML dataset {dataset_id}")
            data = openml.datasets.get_dataset(id_val, download_data=True, download_features_meta_data=True)
            assert isinstance(data, OpenMLDataset)
            x, y, _, _ = data.get_data(target=data.default_target_attribute)
            url = f"https://www.openml.org/search?type=data&id={id_val}"
            dataset = curate_dataset(x=x, y=y, dataset_id=dataset_id)
            if for_annotation:
                get_dataset_description(name=data.name, url=url, x=dataset.x, y=dataset.y, desc=data.description)
                raise SystemExit
            return dataset
        except (OpenMLServerException, ConnectionError, FileNotFoundError) as e:
            print(f"⚠️⚠️⚠️ OpenML exception: {e}")
            sleep(120)
    raise ValueError("Failed to load OpenML dataset")


def load_kaggle_dataset(dataset_id: KaggleDatasetID, for_annotation: bool = False) -> TabularDataset:
    dataset_value = dataset_id.value
    if dataset_value.count('/') == 1:
        dataset_value += '/'
    assert dataset_value.count('/') == 2
    dataset_name, file = dataset_value.rsplit('/', 1)
    print(f"💾 Downloading Kaggle dataset {dataset_id.name}")
    dir_path = None
    if not dataset_name.startswith('c/'):
        dir_path = kagglehub.dataset_download(dataset_name)
        print(f"📂 Kaggle dataset downloaded to {dir_path}")
    df = _read_csv(path=os.path.join(dir_path, file), dataset_id=dataset_id) if file else None
    url = f"https://www.kaggle.com/{dataset_name}"
    dataset = curate_dataset(x=df, y=None, dataset_id=dataset_id, dir_path=dir_path)
    if for_annotation:
        get_dataset_description(name=dataset_value, url=url, x=dataset.x, y=dataset.y)
        raise SystemExit
    return dataset


def load_huggingface_dataset(dataset_id: HuggingFaceDatasetID, for_annotation: bool = False) -> TabularDataset:
    print(f"🤗 Downloading HuggingFace dataset {dataset_id}")
    hf_dataset = datasets.load_dataset(dataset_id.value)
    dataset = curate_dataset(x=hf_dataset, y=None, dataset_id=dataset_id)
    url = f"https://huggingface.co/datasets/{dataset_id.value}"
    if for_annotation:
        get_dataset_description(name=dataset_id.name, url=url, x=dataset.x, y=dataset.y)
        raise SystemExit
    return dataset


def load_url_dataset(dataset_id: UrlDatasetID, for_annotation: bool = False) -> TabularDataset:
    for i in range(10):
        try:
            print(f"💾 Downloading URL dataset {dataset_id.name}")
            csv_path = get_csv_local_path(dataset_id=dataset_id)
            df = _read_csv(path=csv_path, dataset_id=dataset_id)
            dir_path = _get_dir_path(dataset_id)
            dataset = curate_dataset(x=df, y=None, dataset_id=dataset_id, dir_path=dir_path)
            if for_annotation:
                get_dataset_description(name=dataset_id.name, url=dataset_id.value, x=dataset.x, y=dataset.y)
                raise SystemExit
            return dataset
        except HTTPError as e:
            print(f"⚠️⚠️⚠️ URL Download exception: {e}")
            sleep(120)
    raise ValueError("Failed to load URL dataset")


def get_csv_local_path(dataset_id: TabularDatasetID) -> str:
    dataset2local = {UrlDatasetID.REG_PROFESSIONAL_SCIMAGOJR_ACADEMIC_IMPACT: "scimagojr_2024.csv",
                     UrlDatasetID.REG_PROFESSIONAL_ML_DS_AI_JOBS_SALARIES: "salaries.csv",
                     UrlDatasetID.REG_PROFESSIONAL_EMPLOYEE_RENUMERATION_VANCOUBER: "vancouber.csv",
                     UrlDatasetID.REG_SOCIAL_MOVIES_ROTTEN_TOMATOES: "rotten_tomatoes.csv",
                     UrlDatasetID.REG_CONSUMER_BABIES_R_US_PRICES: "babies_r_us.csv",
                     UrlDatasetID.REG_CONSUMER_BIKE_PRICE_BIKEWALE: "bikewale.csv",
                     UrlDatasetID.REG_SOCIAL_BOOKS_GOODREADS: "goodreads.csv",
                     }
    if dataset_id not in dataset2local:
        raise ValueError(f"Dataset ID {dataset_id} not recognized for URL datasets. We must copy-paste it locally.")
    local_filename = dataset2local[dataset_id]
    path = os.path.join(os.path.dirname(__file__), 'url_datasets', local_filename)
    return path


def _read_csv(path: str, dataset_id: TabularDatasetID) -> Optional[DataFrame]:
    sep = ","
    if dataset_id in {KaggleDatasetID.REG_TRANSPORTATION_USED_CAR_MERCEDES_BENZ_ITALY,
                      UrlDatasetID.REG_PROFESSIONAL_EMPLOYEE_RENUMERATION_VANCOUBER,
                      UrlDatasetID.REG_PROFESSIONAL_SCIMAGOJR_ACADEMIC_IMPACT}:
        sep = ";"
    return read_csv(path, sep=sep)


def _get_dir_path(dataset_id: TabularDatasetID) -> Optional[str]:
    # CD18 keeps its image folder next to the CSVs under url_datasets/; it is matched
    # by name because the enum member is not currently registered.
    if dataset_id.name == "REG_IMAGE_CD18_CELLPHONE_PRICE_PREDICTION":
        return os.path.join(os.path.dirname(__file__), 'url_datasets')
    return None
