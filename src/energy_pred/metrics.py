"""Regression metrics used across all tracks."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calc_rmse(y_true, y_pred) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def calc_mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def calc_r2(y_true, y_pred) -> float:
    """R-squared computed directly so it can double as out-of-sample R2 (OSR2).

    Uses the training/validation mean implicitly through the total sum of
    squares of ``y_true``. Returns NaN when the target has zero variance.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ssr = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ssr / sst) if sst > 0 else float("nan")
