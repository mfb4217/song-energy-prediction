"""Command-line entry point that runs one or more modeling tracks."""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from .config import load_config, resolve_path
from .data import load_data
from .io_utils import ensure_dir
from .tracks import (
    make_report_assets,
    run_track_mice_multiple,
    run_track_mice_single,
    run_track_stacked,
    run_track_warmstart,
)

TRACK_LABELS = {
    "mice_single": "MICE_Single",
    "warmstart": "WarmStart",
    "stacked": "Stacked",
    "mice_multiple": "MICE_Multi",
}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the song-energy prediction pipeline.")
    parser.add_argument("--config", default=None, help="Path to config.yaml (default: configs/config.yaml).")
    parser.add_argument(
        "--tracks", nargs="+", default=list(TRACK_LABELS.keys()),
        choices=list(TRACK_LABELS.keys()),
        help="Subset of tracks to run (default: all).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    np.random.seed(config["seed"])

    bundle = load_data(config)
    results_dir = str(resolve_path(config["paths"]["results_dir"]))
    ensure_dir(results_dir)

    runners = {
        "mice_single": run_track_mice_single,
        "warmstart": run_track_warmstart,
        "stacked": run_track_stacked,
        "mice_multiple": run_track_mice_multiple,
    }

    summary_rows = []
    for track in args.tracks:
        _res, best_name, osr2 = runners[track](bundle, config)
        summary_rows.append({"track": TRACK_LABELS[track], "BestModel": best_name, "OSR2": osr2})

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(results_dir, "summary_all_tracks.csv"), index=False)
    make_report_assets(bundle, config, summary_df)
    print("\nAll requested tracks complete. See the results directory for outputs.\n")


if __name__ == "__main__":
    main()
