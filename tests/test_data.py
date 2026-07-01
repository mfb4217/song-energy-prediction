import numpy as np
import pandas as pd

from energy_pred.data import load_data

ALL_FEATURES = [
    "RhythmScore", "AudioLoudness", "VocalContent", "AcousticQuality",
    "InstrumentalScore", "LivePerformanceLikelihood", "MoodScore",
    "TrackDurationMs", "BeatsPerMinute",
]
DF1_FEATURES = ["AudioLoudness", "VocalContent", "InstrumentalScore", "TrackDurationMs"]


def _write_synthetic(data_dir):
    rng = np.random.default_rng(0)

    def block(n, cols):
        return pd.DataFrame({c: rng.normal(size=n) for c in cols})

    df1 = block(30, DF1_FEATURES)
    df1["Energy"] = rng.normal(size=30)
    df2 = block(10, ALL_FEATURES)
    df2["Energy"] = rng.normal(size=10)
    dfval = block(40, ALL_FEATURES)
    dfval["Energy"] = rng.normal(size=40)
    xtest = block(15, ALL_FEATURES)

    df1.to_csv(data_dir / "df1.csv", index=False)
    df2.to_csv(data_dir / "df2.csv", index=False)
    dfval.to_csv(data_dir / "dfval.csv", index=False)
    xtest.to_csv(data_dir / "Xtest.csv", index=False)


def _config(data_dir, results_dir):
    return {
        "seed": 15072,
        "target": "Energy",
        "paths": {
            "data_dir": str(data_dir),
            "results_dir": str(results_dir),
            "files": {
                "df1": "df1.csv", "df2": "df2.csv",
                "dfval": "dfval.csv", "xtest": "Xtest.csv",
            },
        },
    }


def test_load_data_harmonizes_columns(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    _write_synthetic(data_dir)

    bundle = load_data(_config(data_dir, tmp_path / "results"))

    # all frames share the full predictor set, in the same order
    assert bundle.all_pred_cols == sorted(ALL_FEATURES)
    assert bundle.common_cols == DF1_FEATURES
    for frame in (bundle.df1, bundle.df2, bundle.dfval):
        assert [c for c in frame.columns if c != "Energy"] == bundle.all_pred_cols

    # df1's missing predictors are present and null before imputation
    missing_in_df1 = set(ALL_FEATURES) - set(DF1_FEATURES)
    assert bundle.df1[list(missing_in_df1)].isna().all().all()

    # train_union stacks df1 + df2 and tags the source
    assert len(bundle.train_union) == len(bundle.df1) + len(bundle.df2)
    assert set(bundle.train_union["_where"].unique()) == {"df1", "df2"}
