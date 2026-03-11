"""
preprocessing.py – Data Cleaning, Encoding, Scaling & Splitting
================================================================
This module transforms the feature-engineered dataframe into arrays that are
ready for scikit-learn model training.  Key steps:

    1. Define the **virality target** (top 20 % engagement → 1, else 0).
    2. Handle **missing values** with median / mode imputation.
    3. **Encode** categorical variables (one-hot / label).
    4. **Scale** numerical features with StandardScaler.
    5. Perform a stratified **80-20 train-test split**.

Academic note
-------------
Stratified splitting preserves the class distribution in both partitions,
which is critical for imbalanced classification tasks (He & Garcia, 2009).
Standard scaling centres features at zero mean / unit variance, avoiding
bias toward high-magnitude features in distance-based models (e.g. SVM).
"""

from typing import Tuple, List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.utils import (
    get_logger,
    save_dataframe,
    RANDOM_SEED,
    TEST_SIZE,
    VIRALITY_PERCENTILE,
)

logger = get_logger(__name__)


# =========================================================================
# Feature-column selection
# =========================================================================

# These are the columns we will feed into the models.
# They must exist in the feature-engineered dataframe.
NUMERICAL_FEATURES: List[str] = [
    # Textual
    "sentiment_vader",
    "polarity_textblob",
    "subjectivity_textblob",
    "readability_flesch",
    "word_count",
    "hashtag_word_ratio",
    "caption_length",
    "hashtag_count",
    "emoji_count",
    # Temporal
    "hour_of_day",
    "day_of_week",
    # Visual
    "brightness_mean",
    "colour_r_mean",
    "colour_g_mean",
    "colour_b_mean",
    "image_area",
    # Engagement
    "total_engagement",
    "engagement_rate",
    "engagement_velocity",
    "early_engagement_ratio",
]

BINARY_FEATURES: List[str] = [
    "emoji_presence",
    "is_weekend",
    "is_video",
]

ALL_FEATURES: List[str] = NUMERICAL_FEATURES + BINARY_FEATURES


# =========================================================================
# 1. Target Variable Construction
# =========================================================================


def create_virality_label(
    df: pd.DataFrame,
    engagement_col: str = "total_engagement",
    percentile: int = VIRALITY_PERCENTILE,
) -> pd.DataFrame:
    """Create a binary 'viral' target column.

    Posts whose engagement is at or above the given *percentile* threshold
    are labelled 1 (viral); all others are labelled 0 (not viral).

    Parameters
    ----------
    df : pd.DataFrame
    engagement_col : str
        Column used to compute virality.
    percentile : int
        Percentile cut-off (default 80 → top 20 %).

    Returns
    -------
    pd.DataFrame
        Input dataframe with an additional ``viral`` column.
    """
    threshold = np.percentile(df[engagement_col].dropna(), percentile)
    df["viral"] = (df[engagement_col] >= threshold).astype(int)
    logger.info(
        "Virality threshold (P%d): %.1f  →  %d viral / %d not viral",
        percentile,
        threshold,
        df["viral"].sum(),
        (df["viral"] == 0).sum(),
    )
    return df


# =========================================================================
# 2. Missing-Value Handling
# =========================================================================


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values using median (numeric) or mode (categorical).

    Academic note: Median imputation is robust to outliers and is a common
    baseline strategy in applied ML research (Little & Rubin, 2019).
    """
    logger.info("Handling missing values …")

    missing_before = df[ALL_FEATURES].isnull().sum().sum()

    for col in NUMERICAL_FEATURES:
        if col in df.columns and df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.debug("  %s → filled %d NaNs with median %.4f", col, df[col].isnull().sum(), median_val)

    for col in BINARY_FEATURES:
        if col in df.columns and df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)

    missing_after = df[ALL_FEATURES].isnull().sum().sum()
    logger.info(
        "Missing values: %d → %d (imputed %d)",
        missing_before,
        missing_after,
        missing_before - missing_after,
    )

    return df


# =========================================================================
# 3. Feature Scaling
# =========================================================================


def scale_features(
    X_train: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    """Fit a StandardScaler on the training set and transform both sets.

    Academic note: The scaler must be fit **only** on training data to
    prevent data leakage, a common methodological flaw (Kaufman et al., 2012).

    Returns
    -------
    X_train_scaled, X_test_scaled, fitted_scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    logger.info("Features scaled (StandardScaler) – mean ≈ 0, std ≈ 1")
    return X_train_scaled, X_test_scaled, scaler


# =========================================================================
# 4. Master Preprocessing Pipeline
# =========================================================================


def preprocess(
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, List[str]]:
    """Run the complete preprocessing pipeline.

    Steps
    -----
    1. Create virality label.
    2. Impute missing values.
    3. Select feature columns.
    4. Stratified train-test split (80 / 20).
    5. Scale numerical features.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataframe (output of ``engineer_features``).

    Returns
    -------
    X_train : np.ndarray
    X_test  : np.ndarray
    y_train : np.ndarray
    y_test  : np.ndarray
    scaler  : StandardScaler
    feature_names : list[str]
    """
    logger.info("=" * 60)
    logger.info("Starting preprocessing pipeline")
    logger.info("=" * 60)

    # 1. Target variable
    df = create_virality_label(df)

    # 2. Imputation
    df = handle_missing_values(df)

    # 3. Feature selection — keep only columns that exist in the dataframe
    available_features = [c for c in ALL_FEATURES if c in df.columns]
    missing_features = set(ALL_FEATURES) - set(available_features)
    if missing_features:
        logger.warning("Features not found in dataframe (skipped): %s", missing_features)

    X = df[available_features].values
    y = df["viral"].values
    feature_names = available_features

    logger.info("Feature matrix shape: %s   Target shape: %s", X.shape, y.shape)

    # 4. Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y,
    )
    logger.info(
        "Train: %d samples | Test: %d samples  (stratified, %.0f%% split)",
        len(y_train),
        len(y_test),
        (1 - TEST_SIZE) * 100,
    )

    # 5. Scaling
    X_train, X_test, scaler = scale_features(X_train, X_test)

    # Save the processed feature matrix for reproducibility
    processed_df = pd.DataFrame(
        np.vstack([X_train, X_test]),
        columns=feature_names,
    )
    processed_df["viral"] = np.concatenate([y_train, y_test])
    processed_df["split"] = ["train"] * len(y_train) + ["test"] * len(y_test)
    save_dataframe(processed_df, "processed_features.csv")

    return X_train, X_test, y_train, y_test, scaler, feature_names
