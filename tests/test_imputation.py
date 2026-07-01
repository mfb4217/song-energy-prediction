import numpy as np
import pandas as pd

from energy_pred.imputation import fit_scale, mice_impute

PRED_COLS = ["a", "b", "c"]
TARGET = "Energy"


def _frame_with_missing(n=60, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = 2 * a + rng.normal(scale=0.1, size=n)
    c = rng.normal(size=n)
    y = a + b - c
    df = pd.DataFrame({"a": a, "b": b, "c": c, TARGET: y})
    # knock out some entries in column c
    df.loc[df.index[:10], "c"] = np.nan
    return df


def test_mice_fills_all_missing_and_preserves_target():
    df = _frame_with_missing()
    original_target = df[TARGET].copy()
    imputed = mice_impute(df, PRED_COLS, TARGET, random_state=0, max_iter=5)

    assert not imputed[PRED_COLS].isna().any().any()
    # target must be carried through unchanged
    pd.testing.assert_series_equal(imputed[TARGET], original_target, check_names=False)
    assert list(imputed.columns) == PRED_COLS + [TARGET]


def test_mice_fills_columns_absent_from_input_using_reference():
    # A df1-style frame missing two predictor columns entirely is imputed using
    # a complete reference frame (the df2 role), which is how the pipeline runs.
    reference = _frame_with_missing(seed=3).fillna(
        {"c": 0.0}
    )  # reference observes all predictor columns
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], TARGET: [1.0, 2.0, 3.0, 4.0]})
    imputed = mice_impute(
        df, PRED_COLS, TARGET, reference_df=reference, random_state=0, max_iter=3
    )
    assert set(PRED_COLS).issubset(imputed.columns)
    assert not imputed[PRED_COLS].isna().any().any()


def test_fit_scale_standardizes_on_train_only():
    train = _frame_with_missing(seed=1).fillna(0.0)
    val = _frame_with_missing(seed=2).fillna(0.0)
    X_tr, y_tr, X_va, y_va, X_xt, scaler = fit_scale(
        train, val, PRED_COLS, TARGET, xt_df=val[PRED_COLS]
    )
    # training columns should be standardized (mean ~0, std ~1)
    assert np.allclose(X_tr.mean(axis=0), 0.0, atol=1e-8)
    assert np.allclose(X_tr.std(axis=0), 1.0, atol=1e-6)
    assert X_tr.shape[1] == len(PRED_COLS)
    assert X_xt.shape[1] == len(PRED_COLS)
    assert len(y_tr) == len(train)
