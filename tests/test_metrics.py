import numpy as np

from energy_pred.metrics import calc_mae, calc_r2, calc_rmse


def test_perfect_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert calc_rmse(y, y) == 0.0
    assert calc_mae(y, y) == 0.0
    assert calc_r2(y, y) == 1.0


def test_rmse_and_mae_known_values():
    y_true = np.array([0.0, 0.0, 0.0])
    y_pred = np.array([1.0, -1.0, 2.0])
    # errors: 1, 1, 2 -> RMSE = sqrt((1+1+4)/3), MAE = 4/3
    assert calc_rmse(y_true, y_pred) == np.sqrt(6.0 / 3.0)
    assert calc_mae(y_true, y_pred) == 4.0 / 3.0


def test_r2_matches_definition():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = y_true + 0.5
    sst = np.sum((y_true - y_true.mean()) ** 2)
    ssr = np.sum((y_true - y_pred) ** 2)
    assert np.isclose(calc_r2(y_true, y_pred), 1 - ssr / sst)


def test_r2_zero_variance_is_nan():
    y_true = np.array([2.0, 2.0, 2.0])
    y_pred = np.array([1.0, 2.0, 3.0])
    assert np.isnan(calc_r2(y_true, y_pred))
