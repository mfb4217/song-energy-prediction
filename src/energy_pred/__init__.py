"""Energy prediction pipeline for the Scotify audio-features problem.

The package combines a large but partially-observed dataset (df1, 4 of 9
features) with a small fully-observed dataset (df2, all 9 features) to predict
a song's Energy. Four modeling strategies are implemented as separate tracks:
MICE single imputation, warm-start two-stage models, a stacked ensemble, and
MICE multiple imputation.
"""

from .config import load_config

__all__ = ["load_config"]
__version__ = "0.1.0"
