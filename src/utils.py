"""
utils.py – Shared Utility Functions
====================================
This module provides helper constants, logging configuration, and reusable
functions shared across the entire Instagram Virality Prediction pipeline.

Academic note
-------------
Centralising utilities in one module improves code reuse, reduces duplication,
and follows software-engineering best practices recommended for reproducible
research (Wilson et al., 2017 – "Good enough practices in scientific computing").
"""

import os
import logging
import random
from pathlib import Path

import numpy as np

# =============================================================================
# Project-wide Paths
# =============================================================================

# Resolve the project root relative to this file's location (src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure output directories exist at import time
for _dir in [DATA_RAW_DIR, DATA_PROCESSED_DIR, RESULTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Constants
# =============================================================================

# Random seed for full reproducibility across numpy, scikit-learn, etc.
RANDOM_SEED = 42

# Train-test split ratio
TEST_SIZE = 0.20

# Virality threshold (top N-th percentile of engagement is labelled "viral")
VIRALITY_PERCENTILE = 80  # top 20 %

# Cross-validation folds used in GridSearchCV
CV_FOLDS = 5

# =============================================================================
# Logging Configuration
# =============================================================================


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently-formatted logger.

    Parameters
    ----------
    name : str
        Logger name (typically ``__name__`` of the calling module).
    level : int, optional
        Logging level (default ``INFO``).

    Returns
    -------
    logging.Logger
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)-8s %(name)s – %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


# =============================================================================
# Reproducibility Helper
# =============================================================================


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for Python, NumPy and (if available) scikit-learn.

    This ensures that results are reproducible across runs, which is a
    fundamental requirement in academic research.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# =============================================================================
# File I/O Helpers
# =============================================================================


def save_dataframe(df, filename: str, directory: Path = DATA_PROCESSED_DIR):
    """Persist a pandas DataFrame to CSV inside the given directory.

    Parameters
    ----------
    df : pandas.DataFrame
        The dataframe to save.
    filename : str
        Target file name (e.g. ``"features.csv"``).
    directory : Path
        Destination folder (default: ``data/processed/``).
    """
    path = directory / filename
    df.to_csv(path, index=False)
    logger = get_logger("utils")
    logger.info("DataFrame saved → %s  (%d rows × %d cols)", path, *df.shape)
    return path


def load_dataframe(filename: str, directory: Path = DATA_RAW_DIR):
    """Load a CSV file from the given directory into a pandas DataFrame.

    Parameters
    ----------
    filename : str
        CSV file name.
    directory : Path
        Source folder (default: ``data/raw/``).

    Returns
    -------
    pandas.DataFrame
    """
    import pandas as pd

    path = directory / filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    df = pd.read_csv(path)
    logger = get_logger("utils")
    logger.info("DataFrame loaded ← %s  (%d rows × %d cols)", path, *df.shape)
    return df
