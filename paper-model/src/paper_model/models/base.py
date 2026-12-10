from __future__ import annotations
from abc import ABC, abstractmethod
import polars as pl
from typing import Any, Callable, TypeVar, Generic

import numpy as np

ModelType = TypeVar("ModelType")


def predict_by_position(
    data: pl.DataFrame,
    feature_cols: list[str],
    name: str,
    predict_fn: Callable[[pl.DataFrame], np.ndarray],
) -> pl.Series:
    """
    Predicts for the rows of `data` that have complete features and returns a
    Series aligned row-by-row with `data` (null where features are missing).

    Alignment is positional, so it does not depend on (date, id) keys being
    unique or on any join preserving row order.
    """
    complete = (
        ~pl.any_horizontal(pl.col(c).is_null() for c in feature_cols)
        if feature_cols
        else pl.lit(True)
    )
    mask = data.select(complete.alias("m")).get_column("m").to_numpy()
    values = np.full(data.height, np.nan, dtype=np.float64)
    if mask.any():
        values[mask] = np.asarray(
            predict_fn(data.filter(pl.Series(mask))), dtype=np.float64
        ).ravel()
    return pl.Series(name, values, dtype=pl.Float64).fill_nan(None)


class BaseModel(ABC, Generic[ModelType]):
    """Abstract base class for all asset pricing models."""

    def __init__(self, name: str, config: dict[str, Any]):
        self.name = name
        self.config = config
        self.model: ModelType | None = None
        self.evaluation_results: dict[str, Any] = {}
        self.checkpoint_data: pl.DataFrame | None = None

    @abstractmethod
    def train(
        self, train_data: pl.DataFrame, validation_data: pl.DataFrame | None = None
    ) -> None:
        """
        Trains the model using the provided data.

        Args:
            train_data: A Polars DataFrame for training.
            validation_data: An optional Polars DataFrame for hyperparameter tuning.
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, data: pl.DataFrame) -> pl.Series:
        """Generates predictions using the trained model."""
        raise NotImplementedError

    @abstractmethod
    def evaluate(self, y_true: pl.Series, y_pred: pl.Series) -> dict[str, Any]:
        """Evaluates the trained model and returns performance metrics."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name='{self.name}')>"
