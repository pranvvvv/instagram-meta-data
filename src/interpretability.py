"""
interpretability.py – SHAP-Based Model Explanations
=====================================================
This module applies **SHAP (SHapley Additive exPlanations)** to the
best-performing model, providing both **global** and **local** explanations.

Why interpretability matters
----------------------------
In social-media marketing, practitioners need to understand *why* a post is
predicted to go viral — not just *whether* it will.  SHAP values, grounded in
cooperative game theory, decompose each prediction into additive feature
contributions (Lundberg & Lee, 2017).

This module generates:

    1. **Global feature importance** – SHAP summary (bee-swarm) plot showing
       which features matter most across the whole test set.
    2. **Local explanation** – A single viral post is explained, showing the
       exact contribution of each feature to that prediction.
    3. **Dependence plot** – Interaction between the top feature and a
       secondary feature.

Marketing implications
----------------------
* **Content creators** can see whether caption sentiment, posting hour, or
  image brightness most influences virality.
* **Brand managers** can benchmark optimal posting strategies.
* **Researchers** gain transparent, auditable model decisions, strengthening
  the validity of the study.

References
----------
* Lundberg, S. M. & Lee, S.-I. (2017). A Unified Approach to Interpreting
  Model Predictions. *NeurIPS*.
"""

from typing import Dict, Any, List, Optional

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import shap
except ImportError:
    shap = None

from src.utils import get_logger, RESULTS_DIR

logger = get_logger(__name__)

DPI = 300


# =========================================================================
# Helper: Select Best Tree-Based Model
# =========================================================================


def _get_best_tree_model(
    trained_models: Dict[str, Any],
) -> tuple:
    """Return (best_estimator, model_name) for SHAP tree explainer."""
    for name in ["Gradient Boosting", "Random Forest"]:
        if name in trained_models:
            grid = trained_models[name]
            best = grid.best_estimator_ if hasattr(grid, "best_estimator_") else grid
            return best, name
    return None, None


# =========================================================================
# 1. Global Feature Importance – SHAP Summary Plot
# =========================================================================


def shap_summary_plot(
    model,
    X_test: np.ndarray,
    feature_names: List[str],
    model_name: str = "Model",
) -> Optional[np.ndarray]:
    """Generate and save a SHAP bee-swarm summary plot.

    Parameters
    ----------
    model : fitted sklearn estimator
    X_test : np.ndarray
    feature_names : list[str]
    model_name : str

    Returns
    -------
    shap_values : np.ndarray or None
    """
    if shap is None:
        logger.error("SHAP is not installed. Run: pip install shap")
        return None

    logger.info("Computing SHAP values for %s (this may take a moment) …", model_name)

    # TreeExplainer is fast and exact for tree-based models
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # For binary classification, shap_values may be a list [class_0, class_1]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]  # explanations for the positive (viral) class

    # Summary plot (bee-swarm)
    fig = plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values,
        X_test,
        feature_names=feature_names,
        show=False,
    )
    plt.title(f"SHAP Summary Plot – {model_name}", fontsize=14, pad=20)
    plt.tight_layout()

    path = RESULTS_DIR / "shap_summary.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  SHAP summary plot saved → %s", path)

    return shap_values


# =========================================================================
# 2. Local Explanation – Single Viral Post
# =========================================================================


def shap_local_explanation(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    model_name: str = "Model",
) -> None:
    """Explain one correctly-predicted viral post with a SHAP waterfall plot.

    Parameters
    ----------
    model : fitted estimator
    X_test, y_test : arrays
    feature_names : list[str]
    model_name : str
    """
    if shap is None:
        logger.error("SHAP is not installed.")
        return

    logger.info("Generating SHAP local explanation …")

    explainer = shap.TreeExplainer(model)
    shap_values_obj = explainer(X_test)

    # Find the first correctly-predicted viral post
    y_pred = model.predict(X_test)
    viral_idx = np.where((y_test == 1) & (y_pred == 1))[0]

    if len(viral_idx) == 0:
        logger.warning("No correctly-predicted viral posts found; using first viral sample.")
        viral_idx = np.where(y_test == 1)[0]
        if len(viral_idx) == 0:
            logger.warning("No viral posts in test set – skipping local explanation.")
            return

    idx = viral_idx[0]

    # For binary classification the Explanation object may contain two columns
    explanation = shap_values_obj[idx]
    if explanation.values.ndim > 1:
        explanation = explanation[:, 1]  # positive class

    explanation.feature_names = feature_names

    fig = plt.figure(figsize=(10, 7))
    shap.plots.waterfall(explanation, show=False)
    plt.title(f"SHAP Local Explanation – Viral Post (index {idx})", fontsize=13, pad=15)
    plt.tight_layout()

    path = RESULTS_DIR / "shap_local_explanation.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  SHAP local explanation saved → %s", path)


# =========================================================================
# 3. Dependence Plot
# =========================================================================


def shap_dependence_plot(
    shap_values: np.ndarray,
    X_test: np.ndarray,
    feature_names: List[str],
    model_name: str = "Model",
    feature_idx: int = 0,
) -> None:
    """Generate a SHAP dependence plot for the most important feature.

    The dependence plot shows how a single feature's value affects
    predictions, coloured by the interaction feature automatically
    chosen by SHAP.

    Parameters
    ----------
    shap_values : np.ndarray
    X_test : np.ndarray
    feature_names : list[str]
    model_name : str
    feature_idx : int
        Index of the feature to plot (default 0 = most important by SHAP).
    """
    if shap is None:
        logger.error("SHAP is not installed.")
        return

    logger.info("Generating SHAP dependence plot …")

    # Identify top feature by mean |SHAP value|
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_feature_idx = int(np.argmax(mean_abs_shap))

    fig, ax = plt.subplots(figsize=(9, 6))
    shap.dependence_plot(
        top_feature_idx,
        shap_values,
        X_test,
        feature_names=feature_names,
        ax=ax,
        show=False,
    )
    ax.set_title(
        f"SHAP Dependence – '{feature_names[top_feature_idx]}' ({model_name})",
        fontsize=13,
    )
    plt.tight_layout()

    path = RESULTS_DIR / "shap_dependence.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("  SHAP dependence plot saved → %s", path)


# =========================================================================
# Master Interpretability Pipeline
# =========================================================================


def run_interpretability(
    trained_models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
) -> None:
    """Execute the full SHAP interpretability analysis.

    This function:
    1. Selects the best tree-based model.
    2. Computes global SHAP values and plots a summary.
    3. Generates a local explanation for one viral post.
    4. Produces a dependence plot for the top feature.

    Parameters
    ----------
    trained_models : dict
    X_test, y_test : arrays
    feature_names : list[str]
    """
    logger.info("=" * 60)
    logger.info("Starting SHAP interpretability analysis")
    logger.info("=" * 60)

    if shap is None:
        logger.error(
            "SHAP library not found.  Install with:  pip install shap\n"
            "Skipping interpretability module."
        )
        return

    model, model_name = _get_best_tree_model(trained_models)
    if model is None:
        logger.error("No tree-based model available for SHAP explanation.")
        return

    logger.info("Selected model for SHAP analysis: %s", model_name)

    # 1. Global summary
    shap_values = shap_summary_plot(model, X_test, feature_names, model_name)

    if shap_values is None:
        logger.error("SHAP value computation failed.")
        return

    # 2. Local explanation
    shap_local_explanation(model, X_test, y_test, feature_names, model_name)

    # 3. Dependence plot
    shap_dependence_plot(shap_values, X_test, feature_names, model_name)

    logger.info("Interpretability analysis complete – all plots in %s", RESULTS_DIR)

    # --- Print marketing-oriented summary to console ---
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:5]
    logger.info("")
    logger.info("📊  KEY INSIGHT FOR MARKETERS – Top 5 Virality Drivers:")
    for rank, idx in enumerate(top_indices, start=1):
        logger.info(
            "    %d. %-25s  (mean |SHAP| = %.4f)",
            rank,
            feature_names[idx],
            mean_abs[idx],
        )
    logger.info("")
    logger.info(
        "Marketers can use these insights to optimise content strategy:\n"
        "  • Adjust posting times if temporal features rank high.\n"
        "  • Optimise caption sentiment / readability if text features dominate.\n"
        "  • Improve image quality if visual features are influential."
    )
