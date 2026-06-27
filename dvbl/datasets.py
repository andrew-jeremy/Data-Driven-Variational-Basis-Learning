from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def load_digits_splits(
    train_fraction: float = 0.60,
    val_fraction: float = 0.20,
    seed: int = 42,
) -> DatasetSplit:
    if not np.isclose(train_fraction + val_fraction, 0.80):
        raise ValueError("This helper expects train_fraction + val_fraction == 0.80.")
    digits = load_digits()
    X = digits.data.astype(np.float64) / 16.0
    y = digits.target.astype(np.int64)

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X,
        y,
        test_size=1.0 - train_fraction,
        random_state=seed,
        stratify=y,
    )
    relative_test = 0.20 / (1.0 - train_fraction)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp,
        y_tmp,
        test_size=relative_test,
        random_state=seed,
        stratify=y_tmp,
    )
    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
