"""
data_collection.py – Ethical Instagram Metadata Collection
==========================================================
This module collects **publicly available** Instagram post metadata using the
`instaloader` library.  It is designed with strict ethical safeguards:

    1. Only public profiles are scraped.
    2. No personal identifiers (full name, email, phone) are stored.
    3. Rate limits are respected via configurable sleep intervals.
    4. All data is stored locally as CSV — never uploaded.

Academic note
-------------
Ethical web-scraping in social-media research must adhere to:
  • The platform's Terms of Service.
  • Institutional Research Ethics Board guidelines.
  • Data minimisation principles (GDPR Art. 5(1)(c)).

Only metadata that is **necessary** for the research question is collected.
"""

import time
import re
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, List

import pandas as pd
import numpy as np

try:
    import instaloader
except ImportError:
    instaloader = None  # Graceful fallback: collection disabled

try:
    import cv2
except ImportError:
    cv2 = None

from src.utils import DATA_RAW_DIR, get_logger, RANDOM_SEED

logger = get_logger(__name__)

# =============================================================================
# Configuration
# =============================================================================

# Sleep between requests to respect rate limits (seconds)
REQUEST_DELAY = 3.0

# Maximum number of posts to collect per profile (safety cap)
MAX_POSTS_DEFAULT = 300


# =============================================================================
# Helper: emoji counting
# =============================================================================

# Broad regex that captures most Unicode emoji code-points
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)


def count_emojis(text: str) -> int:
    """Count emoji characters in a string."""
    if not text:
        return 0
    return len(_EMOJI_PATTERN.findall(text))


def count_hashtags(text: str) -> int:
    """Return the number of hashtags (#word) in *text*."""
    if not text:
        return 0
    return len(re.findall(r"#\w+", text))


# =============================================================================
# Image-level metadata (brightness, resolution, colour distribution)
# =============================================================================


def compute_image_features(image_path: str) -> dict:
    """Extract visual metadata from a locally-saved image.

    Parameters
    ----------
    image_path : str
        Path to the JPEG/PNG file.

    Returns
    -------
    dict
        Keys: image_width, image_height, brightness_mean,
              colour_r_mean, colour_g_mean, colour_b_mean
    """
    features = {
        "image_width": np.nan,
        "image_height": np.nan,
        "brightness_mean": np.nan,
        "colour_r_mean": np.nan,
        "colour_g_mean": np.nan,
        "colour_b_mean": np.nan,
    }

    if cv2 is None:
        logger.warning("OpenCV not installed – skipping image features.")
        return features

    if not os.path.isfile(image_path):
        return features

    img = cv2.imread(image_path)
    if img is None:
        return features

    h, w = img.shape[:2]
    features["image_width"] = w
    features["image_height"] = h

    # Convert BGR → RGB for intuitive colour channels
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    features["colour_r_mean"] = float(np.mean(img_rgb[:, :, 0]))
    features["colour_g_mean"] = float(np.mean(img_rgb[:, :, 1]))
    features["colour_b_mean"] = float(np.mean(img_rgb[:, :, 2]))

    # Brightness via the V channel of HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    features["brightness_mean"] = float(np.mean(hsv[:, :, 2]))

    return features


# =============================================================================
# Main Collection Function
# =============================================================================


def collect_profile_posts(
    profile_name: str,
    max_posts: int = MAX_POSTS_DEFAULT,
    download_images: bool = True,
    output_filename: Optional[str] = None,
    delay: float = REQUEST_DELAY,
) -> pd.DataFrame:
    """Collect public Instagram post metadata from a single profile.

    Ethical safeguards
    ------------------
    * Only public profiles are accessed — private profiles raise an error.
    * **No personal identifiers** are stored (no full name, email, bio, etc.).
    * A configurable ``delay`` is inserted between API calls.

    Parameters
    ----------
    profile_name : str
        Public Instagram handle (without '@').
    max_posts : int
        Maximum number of posts to collect.
    download_images : bool
        Whether to download post images for visual-feature extraction.
    output_filename : str | None
        CSV file name; defaults to ``<profile_name>_posts.csv``.
    delay : float
        Seconds to sleep between requests.

    Returns
    -------
    pd.DataFrame
        One row per post with metadata columns.
    """
    if instaloader is None:
        raise ImportError(
            "instaloader is required for data collection. "
            "Install it with:  pip install instaloader"
        )

    if output_filename is None:
        output_filename = f"{profile_name}_posts.csv"

    # ---- Initialise Instaloader instance ----
    L = instaloader.Instaloader(
        download_videos=False,
        download_video_thumbnails=False,
        download_geotags=False,
        download_comments=False,  # We only need comment *count*
        save_metadata=False,
        compress_json=False,
        post_metadata_txt_pattern="",  # No extra text files
    )

    logger.info("Fetching profile: %s", profile_name)
    profile = instaloader.Profile.from_username(L.context, profile_name)

    # ---- Ethical gate: skip private profiles ----
    if profile.is_private:
        raise PermissionError(
            f"Profile @{profile_name} is private. "
            "Only public profiles may be scraped for research."
        )

    records: List[dict] = []
    image_dir = DATA_RAW_DIR / f"{profile_name}_images"
    if download_images:
        image_dir.mkdir(parents=True, exist_ok=True)

    for idx, post in enumerate(profile.get_posts()):
        if idx >= max_posts:
            break

        # ---- Core metadata (no personal identifiers) ----
        caption = post.caption or ""
        record = {
            "post_shortcode": post.shortcode,
            "timestamp": post.date_utc.isoformat(),
            "likes": post.likes,
            "comments": post.comments,
            "caption": caption,
            "caption_length": len(caption),
            "hashtag_count": count_hashtags(caption),
            "emoji_count": count_emojis(caption),
            "is_video": post.is_video,
            "media_count": post.mediacount,
        }

        # ---- Download image & extract visual features ----
        if download_images and not post.is_video:
            img_path = image_dir / f"{post.shortcode}.jpg"
            try:
                L.download_pic(str(img_path), post.url, post.date_utc)
                record.update(compute_image_features(str(img_path)))
            except Exception as e:
                logger.warning("Image download failed for %s: %s", post.shortcode, e)
        else:
            # Placeholder NaNs for visual features
            record.update(compute_image_features(""))

        records.append(record)

        # ---- Rate-limit compliance ----
        if (idx + 1) % 10 == 0:
            logger.info("Collected %d / %d posts …", idx + 1, max_posts)
        time.sleep(delay)

    df = pd.DataFrame(records)

    # ---- Persist to CSV ----
    output_path = DATA_RAW_DIR / output_filename
    df.to_csv(output_path, index=False)
    logger.info("Saved %d posts → %s", len(df), output_path)

    return df


# =============================================================================
# Synthetic / Demo Data Generator
# =============================================================================


def generate_synthetic_dataset(
    n_posts: int = 1000,
    output_filename: str = "instagram_posts.csv",
) -> pd.DataFrame:
    """Generate a realistic synthetic Instagram dataset for development & testing.

    This is useful when live scraping is not feasible (e.g. ethics approval
    pending) or for unit-testing the pipeline.  The synthetic distributions
    are modelled after published Instagram engagement statistics.

    Parameters
    ----------
    n_posts : int
        Number of rows to generate (default 1 000).
    output_filename : str
        Name of the output CSV file.

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.RandomState(RANDOM_SEED)

    # Timestamps spread across 6 months
    start = datetime(2025, 1, 1)
    timestamps = pd.date_range(start, periods=n_posts, freq="6h")
    timestamps = timestamps + pd.to_timedelta(rng.randint(0, 3600, n_posts), unit="s")

    # Follower-normalised like & comment counts (log-normal)
    likes = np.round(rng.lognormal(mean=6.0, sigma=1.2, size=n_posts)).astype(int)
    comments = np.round(likes * rng.uniform(0.01, 0.10, n_posts)).astype(int)

    # Caption properties
    caption_lengths = rng.randint(10, 300, n_posts)
    hashtag_counts = rng.poisson(lam=5, size=n_posts)
    emoji_counts = rng.poisson(lam=2, size=n_posts)

    # Visual features (simulate)
    brightness = rng.normal(loc=130, scale=30, size=n_posts).clip(0, 255)
    colour_r = rng.normal(loc=120, scale=40, size=n_posts).clip(0, 255)
    colour_g = rng.normal(loc=115, scale=35, size=n_posts).clip(0, 255)
    colour_b = rng.normal(loc=110, scale=45, size=n_posts).clip(0, 255)
    widths = rng.choice([640, 750, 1080, 1200], size=n_posts)
    heights = rng.choice([640, 750, 1080, 1350], size=n_posts)

    # Captions (placeholder text — adequate for NLP feature extraction)
    sample_captions = [
        "Loving this beautiful sunset! #nature #photography #mood",
        "New product launch 🎉🚀 Check link in bio! #marketing #launch",
        "Throwback to an amazing trip ✈️ #travel #wanderlust",
        "Monday motivation 💪 Keep pushing! #gym #fitness #goals",
        "Delicious homemade pasta 🍝 Recipe in stories #foodie #cooking",
        "Exciting news coming soon... Stay tuned! #teaser #announcement",
        "Happy birthday to my best friend 🎂❤️ #friends #celebration",
        "Just finished reading this incredible book 📚 #reading #knowledge",
        "Weekend vibes 🌊☀️ #beach #relax #summer",
        "Behind the scenes of our latest shoot 📸 #bts #creative",
    ]
    captions = rng.choice(sample_captions, size=n_posts)

    # Early engagement (simulated — normally an approximation)
    early_likes = np.round(likes * rng.uniform(0.1, 0.5, n_posts)).astype(int)

    df = pd.DataFrame(
        {
            "post_shortcode": [f"SYN{i:05d}" for i in range(n_posts)],
            "timestamp": timestamps[:n_posts],
            "likes": likes,
            "comments": comments,
            "caption": captions,
            "caption_length": caption_lengths,
            "hashtag_count": hashtag_counts,
            "emoji_count": emoji_counts,
            "is_video": rng.choice([0, 1], size=n_posts, p=[0.75, 0.25]),
            "media_count": rng.choice([1, 2, 3], size=n_posts, p=[0.6, 0.25, 0.15]),
            "image_width": widths,
            "image_height": heights,
            "brightness_mean": np.round(brightness, 2),
            "colour_r_mean": np.round(colour_r, 2),
            "colour_g_mean": np.round(colour_g, 2),
            "colour_b_mean": np.round(colour_b, 2),
            "early_likes": early_likes,
        }
    )

    # Save
    output_path = DATA_RAW_DIR / output_filename
    df.to_csv(output_path, index=False)
    logger.info("Synthetic dataset saved → %s  (%d rows)", output_path, n_posts)

    return df
