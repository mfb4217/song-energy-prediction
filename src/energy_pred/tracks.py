"""The four modeling tracks and cross-track reporting.

Each track prepares training data differently but shares the model suite where
possible:

1. MICE single    - impute df1+df2 once, then run the full suite.
2. Warm start     - fit stage 1 on df1 (4 features), learn the residual on df2.
3. Stacked        - super-learner over OLS/Lasso/RF base learners on OOF preds.
4. MICE multiple  - repeat imputation m times and average metrics/predictions.
"""

from __future__ import annotations

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, SGDRegressor  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from .config import resolve_path  # noqa: E402
from .data import DataBundle  # noqa: E402
from .imputation import fit_scale, mice_impute  # noqa: E402
from .io_utils import ensure_dir, save_metrics_and_preds  # noqa: E402
from .metrics import calc_mae, calc_r2, calc_rmse  # noqa: E402
from .model_suite import run_model_suite  # noqa: E402
from .plots import (  # noqa: E402
    plot_feature_importance,
    plot_predicted_vs_actual,
    plot_residuals_hist,
)


def _results_dir(config: dict) -> str:
    d = str(resolve_path(config["paths"]["results_dir"]))
    ensure_dir(d)
    return d


def _alphas(config: dict) -> np.ndarray:
    g = config["model_suite"]["alpha_grid"]
    return np.logspace(g["log_min"], g["log_max"], g["num"])


def run_track_mice_single(bundle: DataBundle, config: dict):
    """Track 1: single MICE imputation of the unified train set, full suite."""
    t0 = time.time()
    seed = config["seed"]
    outdir = os.path.join(_results_dir(config), "mice_single")
    ensure_dir(outdir)

    train_raw = bundle.train_union.drop(columns=["_where"])
    train_imp = mice_impute(
        train_raw, bundle.all_pred_cols, bundle.target,
        random_state=seed, max_iter=config["imputation"]["max_iter"],
    )
    val_imp, xt_imp = bundle.dfval.copy(), bundle.xtest.copy()

    X_tr, y_tr, X_va, y_va, X_xt, _ = fit_scale(
        train_imp, val_imp, bundle.all_pred_cols, bundle.target, xt_imp
    )
    (res_df, _val_preds, _test_preds, _best_model, best_name, params,
     mtr_tr, mtr_va, preds_xt_best) = run_model_suite(
        X_tr, y_tr, X_va, y_va, X_xt, outdir,
        feature_names=bundle.all_pred_cols, random_state=seed,
        suite_cfg=config["model_suite"],
    )
    save_metrics_and_preds(outdir, best_name, params, mtr_tr, mtr_va, preds_xt_best)
    print(f"[Track 1] done in {time.time() - t0:.2f}s | best={best_name}")
    return res_df, best_name, mtr_va["OSR2"]


def run_track_warmstart(bundle: DataBundle, config: dict):
    """Track 2: per-model warm start from df1 (stage 1) to df2 (stage 2)."""
    t0 = time.time()
    seed = config["seed"]
    common_feats = bundle.common_cols
    all_pred_cols = bundle.all_pred_cols
    target = bundle.target
    outdir = os.path.join(_results_dir(config), "warmstart_full")
    ensure_dir(outdir)

    results, preds_out = [], {}

    X1 = bundle.df1[common_feats].copy()
    y1 = bundle.df1[target].values
    if X1.isna().any().any():
        imp1 = SimpleImputer(strategy="median")
        X1 = pd.DataFrame(imp1.fit_transform(X1), columns=common_feats, index=bundle.df1.index)
    X2, y2 = bundle.df2[all_pred_cols].values, bundle.df2[target].values
    Xv, yv = bundle.dfval[all_pred_cols].values, bundle.dfval[target].values
    Xt = bundle.xtest[all_pred_cols].values

    # OLS warm start: transfer stage-1 coefficients into stage-2 SGD as its init.
    sgd1 = SGDRegressor(loss="squared_error", penalty=None, max_iter=1000, tol=1e-5,
                        random_state=seed, fit_intercept=False).fit(X1, y1)
    coef_init = np.zeros(len(all_pred_cols))
    for i, f in enumerate(all_pred_cols):
        if f in common_feats:
            coef_init[i] = sgd1.coef_[common_feats.index(f)]
    sgd2 = SGDRegressor(loss="squared_error", penalty=None, max_iter=1000, tol=1e-5,
                        random_state=seed, warm_start=True, fit_intercept=False)
    sgd2.coef_ = coef_init
    sgd2.intercept_ = np.zeros(1)
    sgd2.fit(X2, y2)
    pred_val, pred_xt, pred_tr = sgd2.predict(Xv), sgd2.predict(Xt), sgd2.predict(X2)
    results.append(_warmstart_row("WarmStart_OLS_SGD", y2, pred_tr, yv, pred_val))
    preds_out["WarmStart_OLS_SGD"] = {"val": pred_val, "test": pred_xt, "train": pred_tr, "model": sgd2}

    # Lasso warm start: seed stage-2 LassoCV with the stage-1 coefficient vector.
    alphas = _alphas(config)
    cv_lin = config["model_suite"]["cv_folds_linear"]
    lasso1 = LassoCV(alphas=alphas, cv=cv_lin, random_state=seed, n_jobs=-1).fit(X1, y1)
    lasso2 = LassoCV(alphas=alphas, cv=cv_lin, random_state=seed, n_jobs=-1)
    coef_init = np.zeros(len(all_pred_cols))
    for i, f in enumerate(all_pred_cols):
        if f in common_feats:
            coef_init[i] = lasso1.coef_[common_feats.index(f)]
    lasso2.coef_ = coef_init
    lasso2.fit(X2, y2)
    pred_val, pred_xt, pred_tr = lasso2.predict(Xv), lasso2.predict(Xt), lasso2.predict(X2)
    results.append(_warmstart_row("WarmStart_Lasso", y2, pred_tr, yv, pred_val))
    preds_out["WarmStart_Lasso"] = {"val": pred_val, "test": pred_xt, "train": pred_tr, "model": lasso2}

    # RF residual warm start: stage-1 RF baseline, stage-2 RF on the residual.
    rf1 = RandomForestRegressor(n_estimators=200, random_state=seed).fit(X1, y1)
    base_df2 = rf1.predict(bundle.df2[common_feats].values)
    rf2 = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=2, random_state=seed)
    rf2.fit(X2, y2 - base_df2)
    pred_val = rf1.predict(bundle.dfval[common_feats].values) + rf2.predict(Xv)
    pred_xt = rf1.predict(bundle.xtest[common_feats].values) + rf2.predict(Xt)
    pred_tr = rf1.predict(bundle.df2[common_feats].values) + rf2.predict(X2)
    results.append(_warmstart_row("WarmStart_RF", y2, pred_tr, yv, pred_val))
    preds_out["WarmStart_RF"] = {"val": pred_val, "test": pred_xt, "train": pred_tr, "model": (rf1, rf2)}

    res_df = pd.DataFrame(results).sort_values("val_R2", ascending=False)
    res_df.to_csv(os.path.join(outdir, "metrics_warmstart_val.csv"), index=False)

    best_name = res_df.iloc[0]["model"]
    pack = preds_out[best_name]
    mdl = pack["model"]
    if isinstance(mdl, tuple):
        params = {"rf1": mdl[0].get_params(), "rf2": mdl[1].get_params()}
    else:
        params = mdl.get_params()

    plots_dir = os.path.join(outdir, "plots")
    ensure_dir(plots_dir)
    plot_predicted_vs_actual(yv, pack["val"], f"{best_name} - Validation",
                             os.path.join(plots_dir, "val_pred_vs_actual.png"))
    plot_residuals_hist(yv, pack["val"], f"{best_name} - Residuals (Validation)",
                        os.path.join(plots_dir, "val_residuals.png"))
    plot_predicted_vs_actual(y2, pack["train"], f"{best_name} - Train (df2)",
                             os.path.join(plots_dir, "train_pred_vs_actual.png"))
    plot_residuals_hist(y2, pack["train"], f"{best_name} - Residuals (Train df2)",
                        os.path.join(plots_dir, "train_residuals.png"))
    if "RF" in best_name:
        plot_feature_importance(mdl[1], all_pred_cols, "RF Residual Feature Importance",
                                os.path.join(plots_dir, "feature_importance.png"))

    metrics_train = {"RMSE": calc_rmse(y2, pack["train"]), "MAE": calc_mae(y2, pack["train"]),
                     "R2": calc_r2(y2, pack["train"])}
    metrics_val = {"RMSE": res_df.iloc[0]["val_RMSE"], "MAE": res_df.iloc[0]["val_MAE"],
                   "R2": res_df.iloc[0]["val_R2"]}
    save_metrics_and_preds(outdir, best_name, params, metrics_train, metrics_val, pack["test"])

    print(f"[Track 2] done in {time.time() - t0:.2f}s | best={best_name}")
    return res_df, best_name, metrics_val["R2"]


def _warmstart_row(name, y_tr, pred_tr, y_val, pred_val):
    return {
        "model": name,
        "train_RMSE": calc_rmse(y_tr, pred_tr),
        "train_MAE": calc_mae(y_tr, pred_tr),
        "train_R2": calc_r2(y_tr, pred_tr),
        "val_RMSE": calc_rmse(y_val, pred_val),
        "val_MAE": calc_mae(y_val, pred_val),
        "val_R2": calc_r2(y_val, pred_val),
    }


def run_track_stacked(bundle: DataBundle, config: dict):
    """Track 4: ElasticNet super-learner over OLS/Lasso/RF base learners."""
    t0 = time.time()
    seed = config["seed"]
    outdir = os.path.join(_results_dir(config), "stacked")
    ensure_dir(outdir)

    train_imp = mice_impute(
        bundle.train_union.drop(columns=["_where"]), bundle.all_pred_cols, bundle.target,
        random_state=seed, max_iter=config["imputation"]["max_iter"],
    )
    val_imp, xt_imp = bundle.dfval.copy(), bundle.xtest.copy()
    X_tr, y_tr, X_va, y_va, X_xt, _ = fit_scale(
        train_imp, val_imp, bundle.all_pred_cols, bundle.target, xt_imp
    )

    _base_res, val_preds, test_preds, _bm, _bn, _p, _mt, _mv, _pr = run_model_suite(
        X_tr, y_tr, X_va, y_va, X_xt, os.path.join(outdir, "base"),
        feature_names=bundle.all_pred_cols, random_state=seed, suite_cfg=config["model_suite"],
    )
    base_names = [m for m in ["OLS", "Lasso", "RF"] if m in val_preds]

    # Out-of-fold base predictions keep the meta-model honest (no val leakage).
    alphas = _alphas(config)
    cv_ens = config["model_suite"]["cv_folds_ensemble"]
    kf = KFold(n_splits=cv_ens, shuffle=True, random_state=seed)
    oof_base = {m: np.zeros(len(y_tr)) for m in base_names}
    for tr_idx, ho_idx in kf.split(X_tr):
        Xtr, Xho = X_tr[tr_idx], X_tr[ho_idx]
        ytr = y_tr[tr_idx]
        models_fold = {
            "OLS": LinearRegression().fit(Xtr, ytr),
            "Lasso": LassoCV(alphas=alphas, cv=cv_ens, random_state=seed).fit(Xtr, ytr),
            "RF": RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1).fit(Xtr, ytr),
        }
        for m in base_names:
            src = models_fold.get(m, models_fold["OLS"])
            oof_base[m][ho_idx] = src.predict(Xho)

    meta_X_train = np.column_stack([oof_base[m] for m in base_names])
    meta = ElasticNetCV(
        l1_ratio=config["model_suite"]["elasticnet_l1_ratio"], alphas=alphas,
        cv=cv_ens, random_state=seed, n_jobs=-1,
    ).fit(meta_X_train, y_tr)

    meta_pred_train = meta.predict(meta_X_train)
    meta_pred_val = meta.predict(np.column_stack([val_preds[m] for m in base_names]))
    meta_pred_xt = meta.predict(np.column_stack([test_preds[m] for m in base_names]))

    metrics_train = {"RMSE": calc_rmse(y_tr, meta_pred_train), "MAE": calc_mae(y_tr, meta_pred_train),
                     "ISR2": calc_r2(y_tr, meta_pred_train)}
    metrics_val = {"RMSE": calc_rmse(y_va, meta_pred_val), "MAE": calc_mae(y_va, meta_pred_val),
                   "OSR2": calc_r2(y_va, meta_pred_val)}

    save_metrics_and_preds(outdir, "Stacked_EN", meta.get_params(), metrics_train, metrics_val, meta_pred_xt)

    plots_dir = os.path.join(outdir, "plots")
    ensure_dir(plots_dir)
    plot_predicted_vs_actual(y_va, meta_pred_val, "Stacked - Validation",
                             os.path.join(plots_dir, "val_pred_vs_actual.png"))
    plot_residuals_hist(y_va, meta_pred_val, "Stacked - Residuals (Validation)",
                        os.path.join(plots_dir, "val_residuals.png"))
    plot_predicted_vs_actual(y_tr, meta_pred_train, "Stacked - Train (OOF)",
                             os.path.join(plots_dir, "train_pred_vs_actual.png"))
    plot_residuals_hist(y_tr, meta_pred_train, "Stacked - Residuals (Train OOF)",
                        os.path.join(plots_dir, "train_residuals.png"))

    summary = pd.DataFrame([{
        "model": "Stacked_EN", "RMSE": metrics_val["RMSE"],
        "MAE": metrics_val["MAE"], "OSR2": metrics_val["OSR2"],
    }])
    summary.to_csv(os.path.join(outdir, "model_comparison_metrics.csv"), index=False)

    print(f"[Track 4] done in {time.time() - t0:.2f}s | best=Stacked_EN")
    return summary, "Stacked_EN", metrics_val["OSR2"]


def run_track_mice_multiple(bundle: DataBundle, config: dict, m: int | None = None):
    """Track 5: repeat MICE m times, aggregate metrics, average predictions."""
    t0 = time.time()
    seed = config["seed"]
    m = m if m is not None else config["imputation"]["n_multiple"]
    outdir = os.path.join(_results_dir(config), "mice_multiple")
    ensure_dir(outdir)

    all_metrics = []
    test_preds_per_model = {}
    for i in range(m):
        imp_seed = seed + i
        train_imp = mice_impute(
            bundle.train_union.drop(columns=["_where"]), bundle.all_pred_cols, bundle.target,
            random_state=imp_seed, max_iter=config["imputation"]["max_iter"], sample_posterior=True,
        )
        val_imp, xt_imp = bundle.dfval.copy(), bundle.xtest.copy()
        X_tr, y_tr, X_va, y_va, X_xt, _ = fit_scale(
            train_imp, val_imp, bundle.all_pred_cols, bundle.target, xt_imp
        )
        res_df, _vp, test_preds, _bm, _bn, _p, _mt, _mv, _pr = run_model_suite(
            X_tr, y_tr, X_va, y_va, X_xt, os.path.join(outdir, f"m{i + 1}"),
            feature_names=bundle.all_pred_cols, random_state=seed, suite_cfg=config["model_suite"],
        )
        res_df["imp"] = i + 1
        all_metrics.append(res_df)
        for mdl_name, preds in test_preds.items():
            test_preds_per_model.setdefault(mdl_name, []).append(preds)

    all_metrics = pd.concat(all_metrics, ignore_index=True)
    agg = all_metrics.groupby("model", as_index=False).agg({
        "train_RMSE": "mean", "train_MAE": "mean", "train_R2": "mean",
        "val_RMSE": "mean", "val_MAE": "mean", "val_R2": "mean",
    })
    agg.to_csv(os.path.join(outdir, "model_comparison_aggregated.csv"), index=False)
    best_name = agg.iloc[0]["model"]

    preds_xt_best = np.mean(np.column_stack(test_preds_per_model[best_name]), axis=1)
    metrics_train = {"RMSE": agg.iloc[0]["train_RMSE"], "MAE": agg.iloc[0]["train_MAE"],
                     "OSR2": agg.iloc[0]["train_R2"]}
    metrics_val = {"RMSE": agg.iloc[0]["val_RMSE"], "MAE": agg.iloc[0]["val_MAE"],
                   "OSR2": agg.iloc[0]["val_R2"]}
    save_metrics_and_preds(outdir, best_name, {"note": "Best by mean OSR2 across imputations"},
                           metrics_train, metrics_val, preds_xt_best)

    plots_dir = os.path.join(outdir, "plots")
    ensure_dir(plots_dir)
    plt.figure(figsize=(6, 3.5))
    sns.barplot(data=agg, x="model", y="val_R2")
    plt.title("MICE Multiple - Mean Validation OSR2 by Model")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "val_osr2_mean_by_model.png"), dpi=150)
    plt.close()

    print(f"[Track 5] done in {time.time() - t0:.2f}s | best(by mean OSR2)={best_name}")
    return agg, best_name, metrics_val["OSR2"]


def make_report_assets(bundle: DataBundle, config: dict, summary_df: pd.DataFrame):
    """Write the cross-track comparison chart and summary table."""
    report_dir = os.path.join(_results_dir(config), "report_assets")
    ensure_dir(report_dir)
    plt.figure(figsize=(7, 3.8))
    sns.barplot(data=summary_df, x="track", y="OSR2", hue="track", legend=False, palette="crest")
    plt.title("Validation OSR2 by Track")
    plt.tight_layout()
    plt.savefig(os.path.join(report_dir, "track_osr2_comparison.png"), dpi=150)
    plt.close()
    summary_df.to_csv(os.path.join(report_dir, "final_summary_table.csv"), index=False)
