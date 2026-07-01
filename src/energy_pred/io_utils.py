"""Filesystem helpers for writing metrics, parameters and predictions."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def clean_for_json(obj):
    """Recursively convert numpy types to plain Python types for JSON export."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: clean_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_for_json(x) for x in obj]
    return obj


def save_json(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(clean_for_json(obj), f, indent=2)


def save_metrics_and_preds(track_dir, best_name, params, metrics_train, metrics_val, preds_test):
    """Write the standard per-track artifacts: metrics, best-model params, preds."""
    ensure_dir(track_dir)
    row = {
        "BestModel": best_name,
        **{f"train_{k}": v for k, v in metrics_train.items()},
        **{f"val_{k}": v for k, v in metrics_val.items()},
    }
    pd.DataFrame([row]).to_csv(os.path.join(track_dir, "metrics_full.csv"), index=False)
    save_json(params, os.path.join(track_dir, "best_model_info.json"))
    pd.DataFrame({"Prediction": preds_test}).to_csv(
        os.path.join(track_dir, "best_model_Xtest_predictions.csv"), index=False
    )
