# Song Energy Prediction

Predicting a song's `Energy` from nine audio features, where the training data
is split awkwardly across two sources: a large table missing most of its
columns and a small table with everything.

The core question is how to make use of both. A big table of 950 songs records
only 4 of the 9 features; a second table has all 9 features but only 50 songs.
This repository implements and compares four strategies for combining them, in
Python (primary) and R (cross-check).

## The data

| Dataset | Rows | Features | Role |
| --- | --- | --- | --- |
| `df1` | 950 | 4 of 9 (`AudioLoudness`, `VocalContent`, `InstrumentalScore`, `TrackDurationMs`) + `Energy` | Training (large, partial) |
| `df2` | 50 | all 9 + `Energy` | Training (small, complete) |
| `dfval` | 4,000 | all 9 + `Energy` | Validation only, never used for fitting |
| `Xtest` | 9,633 | all 9, no `Energy` | Held-out test, predictions only |

The nine features are `RhythmScore`, `AudioLoudness`, `VocalContent`,
`AcousticQuality`, `InstrumentalScore`, `LivePerformanceLikelihood`,
`MoodScore`, `TrackDurationMs`, and `BeatsPerMinute`.

The datasets themselves are not included in this repository. Place the four CSV
files in a `data/` directory at the repository root (the paths and filenames
are configurable in `configs/config.yaml`).

## Approach

Every strategy is implemented as a "track". Tracks share a common model suite
(OLS, degree-2 polynomial OLS, Lasso, Ridge, ElasticNet, CART, random forest,
and XGBoost), each tuned by cross-validation, ranked on `dfval` by
out-of-sample R-squared (OSR2).

1. **MICE single imputation.** Fill the five missing columns of `df1` once with
   an iterative imputer, concatenate `df1 + df2` into one 9-feature training
   set, then run the full model suite.
2. **Warm-start / two-stage.** Fit a stage-1 model on `df1` (4 features), then
   fit a stage-2 model on `df2` (9 features) to correct the stage-1 residual.
   Implemented for OLS (coefficient transfer into SGD), Lasso (coefficient
   transfer), and random forest (residual learning).
3. **Stacked ensemble.** Train a super-learner (ElasticNet meta-model) on the
   out-of-fold predictions of OLS/Lasso/RF base learners, avoiding leakage.
4. **MICE multiple imputation.** Repeat the imputation `m` times with posterior
   sampling, fit the suite on each imputed dataset, and average metrics and
   predictions.

Data hygiene is enforced throughout: models are only ever fit on `df1 + df2`,
the target is excluded from imputation, and scalers are fit on the training
data before being applied to validation and test.

## Results

Validation OSR2 on `dfval` (higher is better):

| Track | Best model | OSR2 |
| --- | --- | --- |
| MICE single | Lasso | 0.268 |
| Stacked ensemble | ElasticNet | 0.231 |
| Warm start | Lasso | 0.212 |
| MICE multiple | CART | 0.033 |

Single MICE imputation with a Lasso is the strongest and simplest approach: the
extra machinery of stacking, two-stage residual learning, and multiple
imputation did not beat it here. Regularized linear models consistently
outperformed the tree ensembles, which is unsurprising given only 50 fully
observed training rows.

## Repository structure

```
song-energy-prediction/
├── configs/
│   └── config.yaml            # seed, paths, imputation and model hyperparameters
├── src/energy_pred/
│   ├── cli.py                 # command-line entry point (runs tracks)
│   ├── config.py              # YAML config loading and path resolution
│   ├── data.py                # dataset loading and column harmonization
│   ├── imputation.py          # MICE imputation and train-fitted scaling
│   ├── metrics.py             # RMSE, MAE, R-squared / OSR2
│   ├── model_suite.py         # the shared single-stage model suite
│   ├── plots.py               # diagnostic and reporting plots
│   └── tracks.py              # the four modeling tracks + reporting
├── scripts/
│   ├── run_pipeline.py        # convenience wrapper around the CLI
│   └── deliv3_pt2.R           # standalone R implementation (cross-check)
├── tests/                     # pytest suite (metrics, imputation, data)
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Usage

Put the four CSVs in `data/`, then run all tracks:

```bash
energy-pred
# or, equivalently:
python scripts/run_pipeline.py
```

Run a subset of tracks:

```bash
energy-pred --tracks mice_single stacked
```

Point at a different config:

```bash
energy-pred --config configs/config.yaml --tracks mice_single
```

Outputs are written under `results/`: per-track metrics
(`model_comparison_metrics.csv`), the best model's parameters
(`best_model_info.json`) and `Xtest` predictions
(`best_model_Xtest_predictions.csv`), diagnostic plots, and a cross-track
summary (`summary_all_tracks.csv`).

### R alternative

`scripts/deliv3_pt2.R` reproduces the analysis with a different set of
imputation methods (median, KNN via `VIM`, and `missForest`), each with a
single-stage suite and a two-stage variant. Run it from the repository root
after placing the CSVs in `data/`:

```bash
Rscript scripts/deliv3_pt2.R
```

## Tests

```bash
pytest
```

## Context

This began as a project for MIT 15.072 (Advanced Analytics Edge). The code here
has been reorganized into an installable package; the datasets and the graded
report are not included.

## License

MIT. See [LICENSE](LICENSE).
