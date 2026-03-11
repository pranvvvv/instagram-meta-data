"""
evaluation.py – Evaluation Visualisation Suite
===============================================
This module generates publication-quality plots for the MSc dissertation:

    1. **Confusion matrix** – per model (heatmap).
    2. **ROC curve** – all models overlaid on one plot.
    3. **Feature importance** – bar chart from the best tree-based model.
    4. **Engagement distribution** – histogram with virality threshold.

All plots are saved to the ``results/`` directory in PNG format at 300 DPI,
suitable for inclusion in a LaTeX or Word dissertation document.

Academic note
-------------
Visual evaluation is essential for communicating model performance beyond
single-number metrics.  Confusion matrices reveal class-specific errors
(Stehman, 1997), while ROC curves summarise the trade-off between
sensitivity and specificity across thresholds (Fawcett, 2006).
"""

from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Non-interactive backend for server / CI environments
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

from src.utils import get_logger, RESULTS_DIR

logger = get_logger(__name__)

# Consistent style across all plots
sns.set_theme(style="whitegrid", font_scale=1.1)
FIGSIZE = (8, 6)
DPI = 300


# =========================================================================
# 1. Confusion Matrix
# =========================================================================


def plot_confusion_matrices(
    trained_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Plot and save a confusion matrix for each model.

    Parameters
    ----------
    trained_models : dict
        ``{model_name: fitted_estimator}``
    X_test, y_test : arrays
    """
    logger.info("Generating confusion matrices …")

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Viral", "Viral"],
            yticklabels=["Not Viral", "Viral"],
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(f"Confusion Matrix – {name}")
        plt.tight_layout()

        safe_name = name.replace(" ", "_").lower()
        path = RESULTS_DIR / f"confusion_matrix_{safe_name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        logger.info("  Saved → %s", path)


# =========================================================================
# 2. ROC Curve (all models)
# =========================================================================


def plot_roc_curves(
    trained_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """Overlay ROC curves for every model on a single plot.

    Parameters
    ----------
    trained_models : dict
    X_test, y_test : arrays
    """
    logger.info("Generating ROC curves …")

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for name, model in trained_models.items():
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
        else:
            logger.warning("  %s does not support probability output – skipped.", name)
            continue

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

    # Reference diagonal
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Baseline")

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (ROC) Curves")
    ax.legend(loc="lower right")
    plt.tight_layout()

    path = RESULTS_DIR / "roc_curves.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved → %s", path)


# =========================================================================
# 3. Feature Importance (tree-based models)
# =========================================================================


def plot_feature_importance(
    trained_models: Dict[str, Any],
    feature_names: List[str],
    top_n: int = 15,
) -> None:
    """Plot a horizontal bar chart of feature importances.

    Uses the best tree-based model available (Random Forest or Gradient
    Boosting).  Feature importance is measured by mean decrease in impurity
    (MDI), the default in scikit-learn tree ensembles.

    Parameters
    ----------
    trained_models : dict
    feature_names : list[str]
    top_n : int
        Number of top features to display.
    """
    logger.info("Generating feature importance chart …")

    # Pick the first tree-based model with feature_importances_
    model = None
    model_name = None
    for name in ["Gradient Boosting", "Random Forest"]:
        if name in trained_models:
            est = trained_models[name]
            # GridSearchCV wraps the best estimator
            best = est.best_estimator_ if hasattr(est, "best_estimator_") else est
            if hasattr(best, "feature_importances_"):
                model = best
                model_name = name
                break

    if model is None:
        logger.warning("No tree-based model found – skipping feature importance plot.")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    y_pos = range(len(indices))
    ax.barh(
        y_pos,
        importances[indices][::-1],
        align="center",
        color=sns.color_palette("viridis", len(indices)),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([feature_names[i] for i in indices][::-1])
    ax.set_xlabel("Feature Importance (MDI)")
    ax.set_title(f"Top {top_n} Features – {model_name}")
    plt.tight_layout()

    path = RESULTS_DIR / "feature_importance.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved → %s", path)


# =========================================================================
# 4. Engagement Distribution
# =========================================================================


def plot_engagement_distribution(
    df: pd.DataFrame,
    engagement_col: str = "total_engagement",
    percentile: int = 80,
) -> None:
    """Plot the distribution of engagement scores with a virality threshold.

    Parameters
    ----------
    df : pd.DataFrame
        Feature-engineered dataframe containing *engagement_col*.
    engagement_col : str
    percentile : int
    """
    logger.info("Generating engagement distribution plot …")

    threshold = np.percentile(df[engagement_col].dropna(), percentile)

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.histplot(
        df[engagement_col].dropna(),
        bins=50,
        kde=True,
        color="steelblue",
        ax=ax,
    )
    ax.axvline(
        threshold,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Virality Threshold (P{percentile}) = {threshold:.0f}",
    )
    ax.set_xlabel("Total Engagement (Likes + Comments)")
    ax.set_ylabel("Frequency")
    ax.set_title("Engagement Distribution with Virality Threshold")
    ax.legend()
    plt.tight_layout()

    path = RESULTS_DIR / "engagement_distribution.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  Saved → %s", path)


# =========================================================================
# Master Evaluation Pipeline
# =========================================================================


def run_evaluation(
    trained_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    df: Optional[pd.DataFrame] = None,
) -> None:
    """Execute all evaluation visualisations in sequence.

    Parameters
    ----------
    trained_models : dict
    X_test, y_test : arrays
    feature_names : list[str]
    df : pd.DataFrame | None
        Feature-engineered dataframe (for engagement distribution plot).
    """
    logger.info("=" * 60)
    logger.info("Starting evaluation & visualisation")
    logger.info("=" * 60)

    plot_confusion_matrices(trained_models, X_test, y_test)
    plot_roc_curves(trained_models, X_test, y_test)
    plot_feature_importance(trained_models, feature_names)

    if df is not None and "total_engagement" in df.columns:
        plot_engagement_distribution(df)
    else:
        logger.warning("Engagement distribution plot skipped – dataframe not provided.")

    logger.info("All evaluation plots saved to %s", RESULTS_DIR)
