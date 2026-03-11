"""
feature_engineering.py – Multi-Modal Feature Extraction
=======================================================
This module transforms raw Instagram post metadata into a structured feature
matrix suitable for machine-learning classifiers.  Features are organised into
four theoretically-motivated categories:

    1. **Textual** – Sentiment, readability, lexical properties of captions.
    2. **Temporal** – Posting time characteristics (hour, weekday, weekend).
    3. **Visual** – Image brightness, colour distribution, resolution.
    4. **Engagement** – Early engagement velocity and ratio.

Academic note
-------------
Feature engineering is arguably the most impactful phase in classical ML
pipelines (Domingos, 2012).  Each feature below is grounded in social-media
research literature:

* Sentiment & readability → (Berger & Milkman, 2012)
* Temporal posting patterns → (Bakhshi et al., 2014)
* Visual features → (Khosla et al., 2014)
* Engagement velocity → (Rizoiu et al., 2017)
"""

import re
import warnings
from typing import Optional

import numpy as np
import pandas as pd

# NLP libraries
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

try:
    import textstat
except ImportError:
    textstat = None

from src.utils import get_logger, save_dataframe

logger = get_logger(__name__)

# Initialise VADER once (expensive to rebuild per-row)
_vader = SentimentIntensityAnalyzer()

# Emoji regex (reused from data_collection but self-contained here too)
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)


# =========================================================================
# 1. TEXTUAL FEATURES
# =========================================================================


def _vader_compound(text: str) -> float:
    """Return VADER compound sentiment score in [-1, 1]."""
    if not text or not isinstance(text, str):
        return 0.0
    return _vader.polarity_scores(text)["compound"]


def _textblob_polarity(text: str) -> float:
    """Return TextBlob polarity score in [-1, 1]."""
    if not text or not isinstance(text, str):
        return 0.0
    return TextBlob(text).sentiment.polarity


def _textblob_subjectivity(text: str) -> float:
    """Return TextBlob subjectivity score in [0, 1]."""
    if not text or not isinstance(text, str):
        return 0.0
    return TextBlob(text).sentiment.subjectivity


def _flesch_readability(text: str) -> float:
    """Return Flesch Reading Ease score (higher = easier to read).

    Social-media captions with high readability tend to receive more
    engagement (Tan et al., 2014).
    """
    if textstat is None:
        return np.nan
    if not text or not isinstance(text, str) or len(text.split()) < 3:
        return np.nan
    try:
        return textstat.flesch_reading_ease(text)
    except Exception:
        return np.nan


def _word_count(text: str) -> int:
    if not text or not isinstance(text, str):
        return 0
    return len(text.split())


def _hashtag_word_ratio(text: str) -> float:
    """Ratio of hashtags to total words — a proxy for 'hashtag stuffing'."""
    if not text or not isinstance(text, str):
        return 0.0
    words = text.split()
    if len(words) == 0:
        return 0.0
    hashtags = [w for w in words if w.startswith("#")]
    return len(hashtags) / len(words)


def _emoji_presence(text: str) -> int:
    """Binary: 1 if caption contains at least one emoji, else 0."""
    if not text or not isinstance(text, str):
        return 0
    return 1 if _EMOJI_PATTERN.search(text) else 0


def extract_text_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add textual feature columns to *df* (operates in-place & returns df).

    New columns
    -----------
    sentiment_vader, polarity_textblob, subjectivity_textblob,
    readability_flesch, word_count, hashtag_word_ratio, emoji_presence
    """
    logger.info("Extracting textual features …")
    captions = df["caption"].fillna("")

    df["sentiment_vader"] = captions.apply(_vader_compound)
    df["polarity_textblob"] = captions.apply(_textblob_polarity)
    df["subjectivity_textblob"] = captions.apply(_textblob_subjectivity)
    df["readability_flesch"] = captions.apply(_flesch_readability)
    df["word_count"] = captions.apply(_word_count)
    df["hashtag_word_ratio"] = captions.apply(_hashtag_word_ratio)
    df["emoji_presence"] = captions.apply(_emoji_presence)

    return df


# =========================================================================
# 2. TEMPORAL FEATURES
# =========================================================================


def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive posting-time features from the ``timestamp`` column.

    New columns
    -----------
    hour_of_day, day_of_week, is_weekend
    """
    logger.info("Extracting temporal features …")

    ts = pd.to_datetime(df["timestamp"], errors="coerce")

    df["hour_of_day"] = ts.dt.hour
    df["day_of_week"] = ts.dt.dayofweek  # Monday=0 … Sunday=6
    df["is_weekend"] = (ts.dt.dayofweek >= 5).astype(int)

    return df


# =========================================================================
# 3. VISUAL FEATURES
# =========================================================================


def extract_visual_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure visual columns exist and compute derived metrics.

    If the raw dataset already contains ``brightness_mean``,
    ``colour_r_mean``, etc. (populated during collection), this function
    simply creates the ``image_area`` derived feature.

    New columns
    -----------
    image_area
    """
    logger.info("Extracting / validating visual features …")

    # Ensure expected columns exist (fill with NaN if absent)
    for col in [
        "image_width",
        "image_height",
        "brightness_mean",
        "colour_r_mean",
        "colour_g_mean",
        "colour_b_mean",
    ]:
        if col not in df.columns:
            df[col] = np.nan

    # Derived: total pixel area (proxy for image resolution)
    df["image_area"] = df["image_width"] * df["image_height"]

    return df


# =========================================================================
# 4. ENGAGEMENT FEATURES
# =========================================================================


def extract_engagement_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute engagement-related features.

    New columns
    -----------
    total_engagement, engagement_rate, engagement_velocity,
    early_engagement_ratio

    ``engagement_velocity`` is defined as total engagement divided by the
    number of hours since posting (capped at dataset collection time).
    For the synthetic dataset we approximate this.

    ``early_engagement_ratio`` is the proportion of total likes that
    occurred within the first observation window (``early_likes`` column).
    """
    logger.info("Extracting engagement features …")

    df["total_engagement"] = df["likes"] + df["comments"]

    # Engagement rate (comments-to-likes ratio) — a widely-used metric
    df["engagement_rate"] = np.where(
        df["likes"] > 0,
        df["comments"] / df["likes"],
        0.0,
    )

    # Engagement velocity: here we use a simplified proxy
    # (total engagement per unit, assuming uniform age distribution)
    # In production this should use actual time-delta since posting.
    df["engagement_velocity"] = df["total_engagement"] / (
        df.index + 1
    )  # placeholder normalisation

    # Early engagement ratio
    if "early_likes" in df.columns:
        df["early_engagement_ratio"] = np.where(
            df["likes"] > 0,
            df["early_likes"] / df["likes"],
            0.0,
        )
    else:
        df["early_engagement_ratio"] = np.nan

    return df


# =========================================================================
# Master Feature-Engineering Pipeline
# =========================================================================


def engineer_features(
    df: pd.DataFrame,
    save: bool = True,
    output_filename: str = "features.csv",
) -> pd.DataFrame:
    """Run the full feature-engineering pipeline and return the enriched DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw Instagram post dataframe (as produced by data_collection).
    save : bool
        Whether to persist the result to ``data/processed/``.
    output_filename : str
        File name for the saved CSV.

    Returns
    -------
    pd.DataFrame
        Enriched dataframe with all engineered features.
    """
    logger.info("=" * 60)
    logger.info("Starting feature engineering pipeline")
    logger.info("=" * 60)

    df = extract_text_features(df)
    df = extract_temporal_features(df)
    df = extract_visual_features(df)
    df = extract_engagement_features(df)

    logger.info(
        "Feature engineering complete – %d features × %d samples",
        df.shape[1],
        df.shape[0],
    )

    if save:
        save_dataframe(df, output_filename)

    return df
