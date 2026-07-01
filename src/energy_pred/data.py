"""Dataset loading and column harmonization.

df1 carries only 4 of the 9 predictors, so the missing five columns are added
as NaN and every frame is reordered to a common predictor layout. The two
training frames are concatenated into a single ``train_union`` with a ``_where``
tag recording the source, which the warm-start track relies on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import resolve_path


@dataclass
class DataBundle:
    """Harmonized datasets plus the derived column groupings."""

    df1: pd.DataFrame
    df2: pd.DataFrame
    dfval: pd.DataFrame
    xtest: pd.DataFrame
    train_union: pd.DataFrame
    all_pred_cols: list[str]
    common_cols: list[str]
    target: str


def load_data(config: dict) -> DataBundle:
    target = config["target"]
    data_dir = resolve_path(config["paths"]["data_dir"])
    files = config["paths"]["files"]

    df1 = pd.read_csv(data_dir / files["df1"])
    df2 = pd.read_csv(data_dir / files["df2"])
    dfval = pd.read_csv(data_dir / files["dfval"])
    xtest = pd.read_csv(data_dir / files["xtest"])

    if target not in df2.columns or target not in dfval.columns:
        raise ValueError("Energy column missing in df2/dfval")

    # Features shared by df1 (used later for the two-stage warm-start track).
    common_cols = [c for c in df1.columns if c != target]
    # Full predictor set is the union of every feature across df2 and dfval.
    all_pred_cols = sorted(set(df2.columns).union(set(dfval.columns)) - {target})

    for c in all_pred_cols:
        if c not in df1.columns:
            df1[c] = np.nan

    df1 = df1[[*all_pred_cols, target]] if target in df1.columns else df1[all_pred_cols]
    df2 = df2[[*all_pred_cols, target]]
    dfval = dfval[[*all_pred_cols, target]]
    xtest = xtest[all_pred_cols]

    train_union = pd.concat(
        [df1.assign(_where="df1"), df2.assign(_where="df2")], ignore_index=True
    )

    return DataBundle(
        df1=df1,
        df2=df2,
        dfval=dfval,
        xtest=xtest,
        train_union=train_union,
        all_pred_cols=all_pred_cols,
        common_cols=common_cols,
        target=target,
    )
