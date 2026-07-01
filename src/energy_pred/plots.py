"""Diagnostic and reporting plots for fitted models."""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402

from .io_utils import ensure_dir  # noqa: E402


def plot_predicted_vs_actual(y_true, y_pred, title, path_png):
    plt.figure(figsize=(5, 5))
    plt.scatter(y_true, y_pred, s=18, alpha=0.8)
    hi = max(np.max(y_true), np.max(y_pred))
    lo = min(np.min(y_true), np.min(y_pred))
    plt.plot([lo, hi], [lo, hi], lw=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path_png, dpi=150)
    plt.close()


def plot_residuals_hist(y_true, y_pred, title, path_png):
    resid = y_true - y_pred
    plt.figure(figsize=(5, 3.8))
    plt.hist(resid, bins=30)
    plt.title(title)
    plt.xlabel("Residual")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(path_png, dpi=150)
    plt.close()


def plot_coeffs(model, feature_names, title, path_png, top_k=20):
    if not hasattr(model, "coef_"):
        return
    coefs = np.ravel(model.coef_)
    dfc = pd.DataFrame({"Feature": feature_names, "Coeff": coefs})
    dfc = dfc.reindex(dfc.Coeff.abs().sort_values(ascending=False).index).head(top_k)
    plt.figure(figsize=(6.5, max(2.5, 0.25 * len(dfc))))
    plt.barh(dfc.Feature[::-1], dfc.Coeff[::-1])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path_png, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, title, path_png, top_k=20):
    est = model.best_estimator_ if isinstance(model, GridSearchCV) else model
    if not hasattr(est, "feature_importances_"):
        return
    fi = est.feature_importances_
    df = pd.DataFrame({"Feature": feature_names, "Importance": fi})
    df = df.sort_values("Importance", ascending=False).head(top_k)
    plt.figure(figsize=(6.5, max(2.5, 0.25 * len(df))))
    plt.barh(df.Feature[::-1], df.Importance[::-1])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path_png, dpi=150)
    plt.close()


def plot_cv_r2_path(model, model_name, y_tr, outdir):
    """Plot mean cross-validated R2 as a function of the regularization strength."""
    if not hasattr(model, "alphas_"):
        return

    alphas = np.array(model.alphas_)
    plt.figure(figsize=(6, 4))

    try:
        if hasattr(model, "mse_path_"):
            mse_path = np.array(model.mse_path_)
            # LassoCV: (n_alphas, n_folds); ElasticNetCV: (n_alphas, n_l1_ratios, n_folds)
            if mse_path.ndim == 3:
                mse_mean = np.mean(mse_path, axis=(1, 2))
                mse_std = np.std(mse_path, axis=(1, 2))
            else:
                mse_mean = np.mean(mse_path, axis=1)
                mse_std = np.std(mse_path, axis=1)
            r2_mean = 1 - mse_mean / np.var(y_tr)
            r2_std = mse_std / np.var(y_tr)
        elif hasattr(model, "cv_values_"):
            mse_mean = np.mean(model.cv_values_, axis=1)
            r2_mean = 1 - mse_mean / np.var(y_tr)
            r2_std = np.zeros_like(r2_mean)
        else:
            return
    except Exception as exc:
        print(f"[WARN] CV plot skipped for {model_name}: {exc}")
        return

    if len(alphas) != len(r2_mean):
        print(
            f"[WARN] Skipping {model_name} CV plot: "
            f"alpha length mismatch ({len(alphas)} vs {len(r2_mean)})"
        )
        return

    plt.semilogx(alphas, r2_mean, lw=2, label="Mean CV R2")
    plt.fill_between(alphas, r2_mean - r2_std, r2_mean + r2_std, alpha=0.2)
    if hasattr(model, "alpha_"):
        plt.axvline(model.alpha_, color="r", ls="--", label=f"Best alpha={model.alpha_:.4f}")
    plt.xlabel("alpha (log scale)")
    plt.ylabel("CV R2")
    plt.title(f"{model_name} CV R2 Path")
    plt.legend()
    plt.tight_layout()
    ensure_dir(outdir)
    plt.savefig(os.path.join(outdir, f"{model_name}_cv_r2_path.png"), dpi=150)
    plt.close()


def plot_cv_grid_scores(model, model_name, outdir):
    """Visualize GridSearchCV mean scores (line, heatmap, or top-combos bar)."""
    if not isinstance(model, GridSearchCV) or not hasattr(model, "cv_results_"):
        return
    res = model.cv_results_
    params = model.param_grid
    n_p = len(params)
    plt_dir = os.path.join(outdir, "cv_paths")
    ensure_dir(plt_dir)
    if "mean_test_score" not in res:
        return

    if n_p == 1:
        p = list(params.keys())[0]
        x_vals = [d[p] for d in res["params"]]
        y_vals = res["mean_test_score"]
        plt.figure(figsize=(6, 4))
        plt.plot(x_vals, y_vals, marker="o")
        plt.title(f"{model_name} CV Mean Score vs {p}")
        plt.xlabel(p)
        plt.ylabel("Mean CV Score")
        plt.tight_layout()
        plt.savefig(os.path.join(plt_dir, f"{model_name}_cv_{p}.png"), dpi=150)
        plt.close()
    elif n_p == 2:
        p1, p2 = list(params.keys())
        v1 = sorted({d[p1] for d in res["params"]})
        v2 = sorted({d[p2] for d in res["params"]})
        grid = np.array(res["mean_test_score"]).reshape(len(v1), len(v2))
        plt.figure(figsize=(6, 5))
        sns.heatmap(grid, annot=True, fmt=".3f", cmap="crest", xticklabels=v2, yticklabels=v1)
        plt.title(f"{model_name} CV Score Heatmap\n({p1} vs {p2})")
        plt.xlabel(p2)
        plt.ylabel(p1)
        plt.tight_layout()
        plt.savefig(os.path.join(plt_dir, f"{model_name}_cv_heatmap_{p1}_vs_{p2}.png"), dpi=150)
        plt.close()
    else:
        df = pd.DataFrame(
            {
                "Params": [str(p) for p in res["params"]],
                "Score": res["mean_test_score"],
            }
        ).sort_values("Score", ascending=False)
        plt.figure(figsize=(7, 4))
        sns.barplot(data=df.head(15), x="Score", y="Params", hue="Params", legend=False, palette="crest")
        plt.title(f"{model_name} - Top 15 Param Combos")
        plt.tight_layout()
        plt.savefig(os.path.join(plt_dir, f"{model_name}_cv_top15.png"), dpi=150)
        plt.close()
