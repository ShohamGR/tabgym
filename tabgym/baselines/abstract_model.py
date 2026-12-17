from typing import Tuple, Dict, Optional, Set, List

import numpy as np
import torch
from pandas import DataFrame, Series
from sklearn.decomposition import PCA
from sklearn.preprocessing import LabelEncoder
from skrub import DatetimeEncoder
from tabgym.preprocessing.dates import fit_date_encoders, transform_date_features
from tabgym.preprocessing.feat_types import detect_numerical_features, transform_feature_types
from tabgym.preprocessing.nulls import raise_if_null_target
from tabgym.preprocessing.sparse import densify_objects
from sklearn.model_selection import train_test_split as _sk_train_test_split

from tabgym.core.constants import SEED
from tabgym.preprocessing.splits import do_split
from tabgym.utils.metrics import calculate_metric, Metrics

from tabgym.registry.all_datasets import TabularDatasetID
from tabgym.preprocessing.categorical import fit_categorical_encoders, transform_categorical_features
from tabgym.preprocessing.feat_types import classify_semantic_features
from tabgym.preprocessing.numerical import fit_numerical_median, transform_numerical_features
from tabgym.preprocessing.target import transform_preprocess_y, fit_preprocess_y
from tabgym.preprocessing.text_embeddings import fit_text_encoders, transform_text_features
from tabgym.core.constants import CPU
from tabgym.registry.objects import SupervisedTask
from tabgym.utils.warnings import silence_baselines_prints


_DEFAULT_VAL_RATIO = 0.1
_MAX_VAL_SIZE = 1000


def _robust_split(x: DataFrame, y: Series, test_size: int, is_cls: bool, fold: int):
    """Try stratified split; fall back to unstratified if the dataset is too small."""
    try:
        return do_split(x=x, y=y, test_size=test_size, is_cls=is_cls, fold=fold)
    except ValueError:
        return _sk_train_test_split(x, y, test_size=test_size, random_state=SEED + fold)


def safe_split_to_val(x: DataFrame, y: Series, is_cls: bool, fold: int = -1):
    """Split into train/val with a val_size that is always valid for sklearn.

    Guarantees at least 1 sample in val and 1 in train. For classification on very
    small data where stratification is infeasible, falls back to random split.
    """
    n = len(y)
    val_size = int(n * _DEFAULT_VAL_RATIO)
    val_size = min(val_size, _MAX_VAL_SIZE)
    val_size = max(val_size, 1)
    val_size = min(val_size, max(n - 1, 1))
    return _robust_split(x=x, y=y, test_size=val_size, is_cls=is_cls, fold=fold)


class TabularModel:

    MODEL_NAME: str
    SHORT_NAME: str
    USE_VAL_SPLIT: bool
    USE_MEDIAN_FILLING: bool
    USE_CATEGORICAL_ENCODING: bool
    USE_TEXT_EMBEDDINGS: bool

    def __init__(self, problem_type: SupervisedTask, device: torch.device,
                 dataset: Optional[TabularDatasetID] = None, verbose: bool = False, image_folder: Optional[str] = None):
        assert problem_type in {SupervisedTask.REGRESSION, SupervisedTask.BINARY, SupervisedTask.MULTICLASS}
        self.problem_type = problem_type
        self.dataset = dataset
        self.is_cls = bool(problem_type in {SupervisedTask.BINARY, SupervisedTask.MULTICLASS})
        self.device = device
        self.best_val_loss: Optional[None] = None
        if CPU:
            self.device = torch.device("cpu")
        self.verbose = verbose
        self.model_ = self.initialize_model()
        self.d_output: int = 0
        self.image_folder = image_folder
        self.target_transformer: Optional[LabelEncoder] = None
        self.date_transformers: Dict[str, DatetimeEncoder] = {}
        self.image_transformers: Dict[str, PCA] = {}
        self.numerical_features: Set[str] = set()
        self.numerical_medians: Dict[str, float] = {}
        self.categorical_features: Set[str] = set()
        self.categorical_indices: List[int] = []
        self.categorical_encoders: Dict[str, LabelEncoder] = {}
        self.text_features: Set[str] = set()
        self.text_transformers: Dict[str, PCA] = {}

    def initialize_model(self):
        raise NotImplementedError("Initialize model method not implemented yet")

    def fit(self, x: DataFrame, y: Series):
        x_train, y_train = x.copy(), y.copy()
        if self.USE_VAL_SPLIT:
            x_train, x_val, y_train, y_val = safe_split_to_val(x=x, y=y, is_cls=self.is_cls)
        else:
            x_val, y_val = None, None
        self.fit_preprocessor(x_train=x_train, y_train=y_train)
        x_train, y_train = self.transform_preprocessor(x=x_train, y=y_train)
        if x_val is not None and y_val is not None:
            x_val, y_val = self.transform_preprocessor(x=x_val, y=y_val)
        with silence_baselines_prints():
            self.fit_model(x_train=x_train, y_train=y_train, x_val=x_val, y_val=y_val) # pyright: ignore[reportArgumentType]

    def fit_preprocessor(self, x_train: DataFrame, y_train: Series):
        x_train, y_train = self.do_model_agnostic_preprocessing(x=x_train, y=y_train)
        if self.USE_MEDIAN_FILLING:
            self.numerical_medians = fit_numerical_median(x=x_train, numerical_features=self.numerical_features)
        if self.USE_CATEGORICAL_ENCODING:
            self.categorical_encoders = fit_categorical_encoders(x=x_train, categorical_features=self.categorical_features)
        if self.USE_TEXT_EMBEDDINGS:
            self.text_transformers = fit_text_encoders(x=x_train, text_features=self.text_features, device=self.device)
            print(f"📝 Detected {len(self.text_transformers)} text features: {sorted(self.text_transformers)}")
        self.fit_internal_preprocessor(x=x_train, y=y_train)

    def transform_preprocessor(self, x: DataFrame, y: Optional[Series]) -> Tuple[DataFrame, Optional[Series]]:
        x, y = densify_objects(x=x, y=y)
        x = transform_date_features(x=x, date_transformers=self.date_transformers)
        x = transform_feature_types(x=x, numerical_features=self.numerical_features)
        if y is not None:
            raise_if_null_target(y)
            y = transform_preprocess_y(y=y, scaler=self.target_transformer)
        if self.USE_MEDIAN_FILLING:
            x = transform_numerical_features(x=x, numerical_medians=self.numerical_medians)
        if self.USE_CATEGORICAL_ENCODING:
            x = transform_categorical_features(x=x, categorical_encoders=self.categorical_encoders)
        if self.USE_TEXT_EMBEDDINGS:
            x = transform_text_features(x=x, text_encoders=self.text_transformers, device=self.device)
        return self.transform_internal_preprocessor(x=x, y=y)

    def fit_internal_preprocessor(self, x: DataFrame, y: Series) -> Tuple[DataFrame, Series]: # pyright: ignore[reportReturnType]
        pass

    def transform_internal_preprocessor(self, x: DataFrame, y: Optional[Series]) -> Tuple[DataFrame, Optional[Series]]:
        return x, y

    def fit_model(self, x_train: DataFrame, y_train: Series, x_val: Optional[DataFrame], y_val: Optional[Series]):
        raise NotImplementedError("Fit model method not implemented yet")

    def do_model_agnostic_preprocessing(self, x: DataFrame, y: Series) -> Tuple[DataFrame, Series]:
        raise_if_null_target(y)
        x, y = densify_objects(x=x, y=y) # pyright: ignore[reportAssignmentType]
        self.date_transformers = fit_date_encoders(x=x)
        self.vprint(f"📅 Detected {len(self.date_transformers)} date features: {sorted(self.date_transformers)}")
        # TODO: ConTextTab supports dates natively, perhaps we need to change this to "USE_DATE_TRANSFORMATION"
        x = transform_date_features(x=x, date_transformers=self.date_transformers)
        self.numerical_features = detect_numerical_features(x)
        self.vprint(f"🔢 Detected {len(self.numerical_features)} numerical features: {sorted(self.numerical_features)}")
        x = transform_feature_types(x=x, numerical_features=self.numerical_features)
        semantic_types = classify_semantic_features(x=x, numerical_features=self.numerical_features)
        self.text_features = semantic_types.text_features
        self.categorical_features = semantic_types.categorical_features
        self.categorical_indices = [i for i, c in enumerate(x.columns) if c in self.categorical_features]
        self.target_transformer = fit_preprocess_y(y=y, is_cls=self.is_cls)
        if self.is_cls:
            self.d_output = len(self.target_transformer.classes_) # pyright: ignore[reportOptionalMemberAccess]
        else:
            self.d_output = 1
        # TODO: drop constant columns, where constants means all values are the same (and no nulls)
        return x, y

    def predict(self, x: DataFrame) -> np.ndarray:
        x, _ = self.transform_preprocessor(x=x, y=None)
        return self.predict_from_processed(x=x)

    def predict_from_processed(self, x: DataFrame) -> np.ndarray:
        if not self.is_cls:
            return self.model_.predict(x)
        probs = self.model_.predict_proba(x)
        if self.d_output == 2:
            probs = probs[:, 1]
        return probs

    def score(self, X, y) -> float:
        metrics = self.score_all_metrics(X=X, y=y)
        return metrics.score

    def score_all_metrics(self, X, y) -> Metrics:
        x = X.copy()
        y = y.copy()
        y_true = transform_preprocess_y(y=y, scaler=self.target_transformer)
        y_pred = self.predict(x)
        metrics = calculate_metric(y_true=y_true, y_pred=y_pred, d_output=self.d_output)
        return metrics

    def vprint(self, s: str):
        if self.verbose:
            print(s)
