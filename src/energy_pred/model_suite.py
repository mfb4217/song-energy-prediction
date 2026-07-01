"""The single-stage model suite shared by several tracks.

Fits OLS, degree-2 polynomial OLS, Lasso/Ridge/ElasticNet (CV), CART, random
forest and (if available) XGBoost on a prepared design matrix, ranks them by
validation R2, writes a comparison table and diagnostic plots, and returns the
best model together with its Xtest predictions.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, Lasso, LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor

from .io_utils import ensure_dir
from .metrics import calc_mae, calc_r2, calc_rmse
from .plots import (
    plot_coeffs,
    plot_cv_grid_scores,
    plot_cv_r2_path,
    plot_feature_importance,
    plot_predicted_vs_actual,
    plot_residuals_hist,
)

try:
    from xgboost import XGBRegressor

    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False


def _alpha_grid(suite_cfg: dict) -> np.ndarray:
    g = suite_cfg["alpha_grid"]
    return np.logspace(g["log_min"], g["log_max"], g["num"])


def run_model_suite(X_tr, y_tr, X_va, y_va, X_xt, outdir, feature_names, random_state, suite_cfg):
    """Fit the full suite and return best model, params, metrics and preds."""
    ensure_dir(outdir)
    results = []
    val_preds = {}
    test_preds = {}

    diag_dir = os.path.join(outdir, "diagnostics")
    ensure_dir(diag_dir)

    alphas = _alpha_grid(suite_cfg)
    cv_lin = suite_cfg["cv_folds_linear"]
    cv_ens = suite_cfg["cv_folds_ensemble"]

    # 1) OLS
    ols = LinearRegression().fit(X_tr, y_tr)
    val_preds["OLS"] = ols.predict(X_va)
    test_preds["OLS"] = ols.predict(X_xt)
    results.append(
        ("OLS", calc_rmse(y_va, val_preds["OLS"]), calc_mae(y_va, val_preds["OLS"]),
         calc_r2(y_va, val_preds["OLS"]))
    )

    # 2) Polynomial features + interactions (degree 2)
    poly = PolynomialFeatures(degree=2, include_bias=False)
    Xtr_p = poly.fit_transform(X_tr)
    Xva_p = poly.transform(X_va)
    Xxt_p = poly.transform(X_xt)
    lr_poly = LinearRegression().fit(Xtr_p, y_tr)
    val_preds["PolyInt"] = lr_poly.predict(Xva_p)
    test_preds["PolyInt"] = lr_poly.predict(Xxt_p)
    results.append(
        ("PolyInt", calc_rmse(y_va, val_preds["PolyInt"]), calc_mae(y_va, val_preds["PolyInt"]),
         calc_r2(y_va, val_preds["PolyInt"]))
    )

    # 3) Regularized linear models (cross-validated)
    lasso = LassoCV(alphas=alphas, cv=cv_lin, random_state=random_state, n_jobs=-1).fit(X_tr, y_tr)
    ridge = RidgeCV(alphas=alphas, cv=cv_lin).fit(X_tr, y_tr)
    en = ElasticNetCV(
        l1_ratio=suite_cfg["elasticnet_l1_ratio"], alphas=alphas, cv=cv_lin,
        random_state=random_state, n_jobs=-1,
    ).fit(X_tr, y_tr)

    plot_cv_r2_path(lasso, "Lasso", y_tr, diag_dir)

    for name, mdl in [("Lasso", lasso), ("Ridge", ridge), ("ElasticNet", en)]:
        val_preds[name] = mdl.predict(X_va)
        test_preds[name] = mdl.predict(X_xt)
        results.append(
            (name, calc_rmse(y_va, val_preds[name]), calc_mae(y_va, val_preds[name]),
             calc_r2(y_va, val_preds[name]))
        )

    # 4) CART (tuned via cost-complexity pruning)
    ccp = suite_cfg["cart_ccp_alpha"]
    cart = GridSearchCV(
        DecisionTreeRegressor(random_state=random_state),
        {"ccp_alpha": np.linspace(ccp["min"], ccp["max"], ccp["num"])},
        cv=cv_lin, n_jobs=-1,
    ).fit(X_tr, y_tr)
    val_preds["CART"] = cart.predict(X_va)
    test_preds["CART"] = cart.predict(X_xt)
    results.append(
        ("CART", calc_rmse(y_va, val_preds["CART"]), calc_mae(y_va, val_preds["CART"]),
         calc_r2(y_va, val_preds["CART"]))
    )
    plot_cv_grid_scores(cart, "CART", diag_dir)

    # 5) Random forest
    rf_cfg = suite_cfg["random_forest"]
    rf = GridSearchCV(
        RandomForestRegressor(n_estimators=rf_cfg["n_estimators"], random_state=random_state, n_jobs=-1),
        {
            "max_features": [max(1, int(np.sqrt(X_tr.shape[1])))],
            "min_samples_leaf": rf_cfg["min_samples_leaf"],
        },
        cv=cv_ens, n_jobs=-1,
    ).fit(X_tr, y_tr)
    val_preds["RF"] = rf.predict(X_va)
    test_preds["RF"] = rf.predict(X_xt)
    results.append(
        ("RF", calc_rmse(y_va, val_preds["RF"]), calc_mae(y_va, val_preds["RF"]),
         calc_r2(y_va, val_preds["RF"]))
    )
    plot_cv_grid_scores(rf, "RandomForest", diag_dir)

    # 6) XGBoost (optional dependency)
    if XGB_AVAILABLE:
        xgb_cfg = suite_cfg["xgboost"]
        xgb = GridSearchCV(
            XGBRegressor(
                random_state=random_state, n_estimators=xgb_cfg["n_estimators"],
                subsample=1.0, tree_method="hist", n_jobs=-1,
            ),
            {
                "max_depth": xgb_cfg["max_depth"],
                "learning_rate": xgb_cfg["learning_rate"],
                "colsample_bytree": xgb_cfg["colsample_bytree"],
                "min_child_weight": xgb_cfg["min_child_weight"],
            },
            cv=cv_ens, n_jobs=-1,
        ).fit(X_tr, y_tr)
        val_preds["XGB"] = xgb.predict(X_va)
        test_preds["XGB"] = xgb.predict(X_xt)
        results.append(
            ("XGB", calc_rmse(y_va, val_preds["XGB"]), calc_mae(y_va, val_preds["XGB"]),
             calc_r2(y_va, val_preds["XGB"]))
        )
        plot_cv_grid_scores(xgb, "XGBoost", diag_dir)
    else:
        xgb = None

    # Assemble train + validation metrics for every model.
    model_list = [
        ("OLS", ols), ("PolyInt", lr_poly), ("Lasso", lasso), ("Ridge", ridge),
        ("ElasticNet", en), ("CART", cart), ("RF", rf),
    ]
    if XGB_AVAILABLE:
        model_list.append(("XGB", xgb))

    model_entries = []
    for name, mdl in model_list:
        if name == "PolyInt":
            yhat_tr = lr_poly.predict(Xtr_p)
            yhat_va = val_preds["PolyInt"]
        else:
            yhat_tr = mdl.predict(X_tr)
            yhat_va = val_preds[name]
        model_entries.append({
            "model": name,
            "train_RMSE": calc_rmse(y_tr, yhat_tr),
            "train_MAE": calc_mae(y_tr, yhat_tr),
            "train_R2": calc_r2(y_tr, yhat_tr),
            "val_RMSE": calc_rmse(y_va, yhat_va),
            "val_MAE": calc_mae(y_va, yhat_va),
            "val_R2": calc_r2(y_va, yhat_va),
        })

    res_df = pd.DataFrame(model_entries).sort_values("val_R2", ascending=False)
    res_df.to_csv(os.path.join(outdir, "model_comparison_metrics.csv"), index=False)

    best_name = res_df.iloc[0]["model"]
    model_map = {
        "OLS": ols, "PolyInt": lr_poly, "Lasso": lasso, "Ridge": ridge,
        "ElasticNet": en, "CART": cart, "RF": rf,
        "XGB": xgb if XGB_AVAILABLE else None,
    }
    best_model = model_map[best_name]

    # A cross-validated Lasso is refit as a plain Lasso at its chosen alpha so
    # the persisted params describe the deployed estimator.
    if best_name == "Lasso":
        best_model = Lasso(alpha=best_model.alpha_, random_state=random_state).fit(X_tr, y_tr)

    params = best_model.best_params_.copy() if isinstance(best_model, GridSearchCV) else best_model.get_params().copy()

    yhat_tr = lr_poly.predict(Xtr_p) if best_name == "PolyInt" else best_model.predict(X_tr)
    metrics_train = {
        "RMSE": calc_rmse(y_tr, yhat_tr),
        "MAE": calc_mae(y_tr, yhat_tr),
        "ISR2": calc_r2(y_tr, yhat_tr),
    }
    metrics_val = {
        "RMSE": res_df.iloc[0]["val_RMSE"],
        "MAE": res_df.iloc[0]["val_MAE"],
        "OSR2": res_df.iloc[0]["val_R2"],
    }

    if best_name == "PolyInt":
        preds_val_best = val_preds["PolyInt"]
        preds_xt_best = test_preds["PolyInt"]
    else:
        preds_val_best = best_model.predict(X_va)
        preds_xt_best = best_model.predict(X_xt)

    plots_dir = os.path.join(outdir, "plots")
    ensure_dir(plots_dir)
    plot_predicted_vs_actual(y_va, preds_val_best, f"{best_name} - Validation",
                             os.path.join(plots_dir, "val_pred_vs_actual.png"))
    plot_residuals_hist(y_va, preds_val_best, f"{best_name} - Residuals (Validation)",
                        os.path.join(plots_dir, "val_residuals.png"))
    plot_predicted_vs_actual(y_tr, yhat_tr, f"{best_name} - Train",
                             os.path.join(plots_dir, "train_pred_vs_actual.png"))
    plot_residuals_hist(y_tr, yhat_tr, f"{best_name} - Residuals (Train)",
                        os.path.join(plots_dir, "train_residuals.png"))

    if best_name == "PolyInt":
        feat_names_poly = PolynomialFeatures(degree=2, include_bias=False).fit(
            pd.DataFrame(X_tr)
        ).get_feature_names_out()
        plot_coeffs(lr_poly, feat_names_poly, "Polynomial Coefficients (top 20)",
                    os.path.join(plots_dir, "coeffs_poly.png"))
    elif best_name in ["OLS", "Lasso", "Ridge", "ElasticNet"]:
        plot_coeffs(best_model, feature_names, f"{best_name} Coefficients (top 20)",
                    os.path.join(plots_dir, "coeffs_linear.png"))
    elif best_name in ["RF", "CART", "XGB"]:
        plot_feature_importance(best_model, feature_names, f"{best_name} Feature Importance (top 20)",
                                os.path.join(plots_dir, "feature_importance.png"))

    return res_df, val_preds, test_preds, best_model, best_name, params, metrics_train, metrics_val, preds_xt_best
