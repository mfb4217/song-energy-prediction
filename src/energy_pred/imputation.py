"""Imputation (MICE / IterativeImputer) and train-fitted scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler


def mice_impute(
    df: pd.DataFrame,
    all_pred_cols: list[str],
    target: str,
    reference_df: pd.DataFrame | None = None,
    random_state: int = 15072,
    max_iter: int = 15,
    sample_posterior: bool = False,
) -> pd.DataFrame:
    """Impute missing predictors with scikit-learn's IterativeImputer (MICE).

    The imputer is fit on ``reference_df`` when provided (otherwise on ``df``
    itself), then applied to ``df``. The target column is carried through
    untouched so it is never used during imputation.
    """
    df = df.copy()
    y = df[target] if target in df.columns else None
    X = df.reindex(columns=all_pred_cols, fill_value=np.nan)
    ref = (
        reference_df.reindex(columns=all_pred_cols, fill_value=np.nan)
        if reference_df is not None
        else X
    )
    imputer = IterativeImputer(
        random_state=random_state, max_iter=max_iter, sample_posterior=sample_posterior
    )
    imputer.fit(ref)
    X_imp = pd.DataFrame(imputer.transform(X), columns=all_pred_cols, index=X.index)
    if y is not None:
        X_imp[target] = y.values
    return X_imp


def fit_scale(train_df, val_df, all_pred_cols, target, xt_df=None):
    """Standardize predictors using statistics fit on the training frame only."""
    scaler = StandardScaler().fit(train_df[all_pred_cols].values)
    X_tr = scaler.transform(train_df[all_pred_cols])
    X_va = scaler.transform(val_df[all_pred_cols])
    X_xt = scaler.transform(xt_df[all_pred_cols]) if xt_df is not None else None
    y_tr = train_df[target].values if target in train_df.columns else None
    y_va = val_df[target].values if target in val_df.columns else None
    return X_tr, y_tr, X_va, y_va, X_xt, scaler
