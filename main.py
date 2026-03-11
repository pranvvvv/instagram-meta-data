"""
main.py – End-to-End Pipeline for Instagram Virality Prediction
================================================================
This script orchestrates the complete machine-learning pipeline:

    1. Data loading (or synthetic data generation for development).
    2. Feature engineering (text, temporal, visual, engagement).
    3. Preprocessing (imputation, scaling, stratified split).
    4. Model training & hyperparameter tuning (RF, GB, SVM).
    5. Evaluation & visualisation (confusion matrix, ROC, etc.).
    6. SHAP interpretability analysis.

Usage
-----
    python main.py

All outputs (plots, CSVs) are saved to the ``results/`` folder.

Academic note
-------------
Running the entire pipeline from a single entry-point ensures
**reproducibility** — a cornerstone of credible ML research
(Pineau et al., 2021 – "Improving Reproducibility in Machine Learning
Research").
"""

import sys
import time
from pathlib import Path

# Ensure the project root is on sys.path so that `src.*` imports work
# regardless of the working directory.
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import get_logger, set_global_seed, DATA_RAW_DIR
from src.data_collection import generate_synthetic_dataset
from src.feature_engineering import engineer_features
from src.preprocessing import preprocess
from src.models import train_and_compare
from src.evaluation import run_evaluation
from src.interpretability import run_interpretability

logger = get_logger("main")

# =========================================================================
# Configuration
# =========================================================================

# If you have a real scraped dataset, set this to its filename inside data/raw/
RAW_DATA_FILENAME = "instagram_posts.csv"

# Number of synthetic posts to generate if no real data is available
SYNTHETIC_N_POSTS = 1000


# =========================================================================
# Pipeline
# =========================================================================


def main() -> None:
    """Run the full virality-prediction pipeline."""

    start_time = time.time()

    set_global_seed()
    logger.info("=" * 70)
    logger.info("  Instagram Virality Prediction – MSc Dissertation Pipeline")
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # STEP 1: Data Loading
    # ------------------------------------------------------------------
    logger.info("\n▶ STEP 1 / 6 — Data Loading")
    raw_path = DATA_RAW_DIR / RAW_DATA_FILENAME

    if raw_path.exists():
        import pandas as pd

        df = pd.read_csv(raw_path)
        logger.info("Loaded real dataset from %s  (%d rows)", raw_path, len(df))
    else:
        logger.info(
            "No dataset found at %s — generating synthetic data (%d posts).",
            raw_path,
            SYNTHETIC_N_POSTS,
        )
        df = generate_synthetic_dataset(n_posts=SYNTHETIC_N_POSTS)

    # ------------------------------------------------------------------
    # STEP 2: Feature Engineering
    # ------------------------------------------------------------------
    logger.info("\n▶ STEP 2 / 6 — Feature Engineering")
    df = engineer_features(df, save=True)

    # ------------------------------------------------------------------
    # STEP 3: Preprocessing
    # ------------------------------------------------------------------
    logger.info("\n▶ STEP 3 / 6 — Preprocessing")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df)

    # ------------------------------------------------------------------
    # STEP 4: Model Training
    # ------------------------------------------------------------------
    logger.info("\n▶ STEP 4 / 6 — Model Training & Hyperparameter Tuning")
    trained_models, comparison_df = train_and_compare(
        X_train, X_test, y_train, y_test
    )

    # ------------------------------------------------------------------
    # STEP 5: Evaluation & Visualisation
    # ------------------------------------------------------------------
    logger.info("\n▶ STEP 5 / 6 — Evaluation & Visualisation")
    run_evaluation(
        trained_models=trained_models,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
        df=df,
    )

    # ------------------------------------------------------------------
    # STEP 6: SHAP Interpretability
    # ------------------------------------------------------------------
    logger.info("\n▶ STEP 6 / 6 — SHAP Interpretability Analysis")
    run_interpretability(
        trained_models=trained_models,
        X_test=X_test,
        y_test=y_test,
        feature_names=feature_names,
    )

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    elapsed = time.time() - start_time
    logger.info("")
    logger.info("=" * 70)
    logger.info("  Pipeline complete in %.1f seconds", elapsed)
    logger.info("  Results saved to:  results/")
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
