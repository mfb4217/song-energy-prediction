#!/usr/bin/env python
"""Thin wrapper so the pipeline can be run as a script.

Equivalent to the installed console command ``energy-pred``. Examples:

    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --tracks mice_single
    python scripts/run_pipeline.py --config configs/config.yaml --tracks mice_single stacked
"""

from energy_pred.cli import main

if __name__ == "__main__":
    main()
