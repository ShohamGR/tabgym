from typing import Optional, Tuple

from pandas import DataFrame, Series, SparseDtype


def densify_objects(x: DataFrame, y: Optional[Series]) -> Tuple[DataFrame, Optional[Series]]:
    # Callers frequently pass an ``iloc`` slice. Assigning into that view raises
    # SettingWithCopyWarning and can unpredictably mutate the parent frame.
    # Preprocessing owns its returned frame, not the caller's input object.
    x = DataFrame({col: densify_series(x[col]) for col in x.columns}, index=x.index)
    if y is not None:
        y = densify_series(y)
    return x, y


def densify_series(s: Series) -> Series:
    if not isinstance(s.dtype, SparseDtype):
        return s
    return s.sparse.to_dense()
