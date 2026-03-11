"""
models.py – Model Training with Hyperparameter Tuning
======================================================
This module trains and compares three classical machine-learning classifiers
for the binary virality prediction task:

    1. **Random Forest** – An ensemble of decision trees with bagging,
       well suited for tabular data and naturally outputs feature importances
       (Breiman, 2001).

    2. **Gradient Boosting** – Sequential boosting of weak learners;
       consistently achieves state-of-the-art results on structured data
       (Friedman, 2001).

    3. **Support Vector Machine (SVM)** – A maximum-margin classifier;
       effective in moderate-dimensional spaces (Cortes & Vapnik, 1995).

All models are tuned using **GridSearchCV** with **5-fold stratified
cross-validation**, selecting the configuration that maximises the F1-score,
which is appropriate for imbalanced datasets.

Academic note
-------------
We deliberately avoid deep learning to maintain **model interpretability**,
a growing expectation in applied ML research (Rudin, 2019 – "Stop explaining
black box machine learning models for high stakes decisions and use
interpretable models instead").
"""

from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from src.utils import get_logger, RANDOM_SEED, CV_FOLDS, RESULTS_DIR

logger = get_logger(__name__)


# =========================================================================
# Hyperparameter Grids
# =========================================================================

# Grids are deliberately kept moderate in size so that the full search
# completes in reasonable time on a standard laptop (≈ 5–15 min total).

RF_PARAM_GRID: Dict[str, list] = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 20, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

GB_PARAM_GRID: Dict[str, list] = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.2],
    "subsample": [0.8, 1.0],
}

SVM_PARAM_GRID: Dict[str, list] = {
    "C": [0.1, 1, 10],
    "kernel": ["rbf", "linear"],
    "gamma": ["scale", "auto"],
}


# =========================================================================
# Individual Model Trainers
# =========================================================================


def _run_grid_search(
    estimator,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    name: str,
) -> GridSearchCV:
    """Fit a GridSearchCV and return the fitted search object.

    Parameters
    ----------
    estimator : sklearn estimator
    param_grid : dict
    X_train, y_train : arrays
    name : str
        Human-readable model name (for logging).

    Returns
    -------
    GridSearchCV (fitted)
    """
    logger.info("Training %s with GridSearchCV (%d-fold) …", name, CV_FOLDS)

    grid = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        scoring="f1",          # optimise for F1 given class imbalance
        cv=CV_FOLDS,
        n_jobs=-1,             # use all CPU cores
        verbose=0,
        refit=True,            # refit best model on full training set
    )
    grid.fit(X_train, y_train)

    logger.info(
        "  Best F1 (CV): %.4f  |  Params: %s",
        grid.best_score_,
        grid.best_params_,
    )
    return grid


def train_random_forest(
    X_train: np.ndarray, y_train: np.ndarray
) -> GridSearchCV:
    """Train a Random Forest classifier with grid search."""
    rf = RandomForestClassifier(random_state=RANDOM_SEED)
    return _run_grid_search(rf, RF_PARAM_GRID, X_train, y_train, "Random Forest")


def train_gradient_boosting(
    X_train: np.ndarray, y_train: np.ndarray
) -> GridSearchCV:
    """Train a Gradient Boosting classifier with grid search."""
    gb = GradientBoostingClassifier(random_state=RANDOM_SEED)
    return _run_grid_search(gb, GB_PARAM_GRID, X_train, y_train, "Gradient Boosting")


def train_svm(
    X_train: np.ndarray, y_train: np.ndarray
) -> GridSearchCV:
    """Train a Support Vector Machine classifier with grid search.

    Note: ``probability=True`` is required for ROC-AUC computation.
    """
    svc = SVC(random_state=RANDOM_SEED, probability=True)
    return _run_grid_search(svc, SVM_PARAM_GRID, X_train, y_train, "SVM")


# =========================================================================
# Evaluation Helper
# =========================================================================


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    name: str,
) -> Dict[str, float]:
    """Compute standard classification metrics for a fitted model.

    Returns
    -------
    dict
        Keys: accuracy, precision, recall, f1, roc_auc
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan,
    }
    return metrics


# =========================================================================
# Master Training & Comparison Pipeline
# =========================================================================


def train_and_compare(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Train all three classifiers, evaluate, and print a comparison table.

    Returns
    -------
    trained_models : dict
        ``{model_name: fitted_grid_search_object}``
    comparison_df : pd.DataFrame
        One row per model with all metrics.
    """
    logger.info("=" * 60)
    logger.info("Starting model training & comparison")
    logger.info("=" * 60)

    trained_models: Dict[str, Any] = {}
    results = []

    # --- 1. Random Forest ---
    rf_grid = train_random_forest(X_train, y_train)
    trained_models["Random Forest"] = rf_grid
    results.append(evaluate_model(rf_grid, X_test, y_test, "Random Forest"))

    # --- 2. Gradient Boosting ---
    gb_grid = train_gradient_boosting(X_train, y_train)
    trained_models["Gradient Boosting"] = gb_grid
    results.append(evaluate_model(gb_grid, X_test, y_test, "Gradient Boosting"))

    # --- 3. SVM ---
    svm_grid = train_svm(X_train, y_train)
    trained_models["SVM"] = svm_grid
    results.append(evaluate_model(svm_grid, X_test, y_test, "SVM"))

    # --- Comparison table ---
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values("F1-Score", ascending=False).reset_index(
        drop=True
    )

    logger.info("\n%s", comparison_df.to_string(index=False))

    # Save to CSV
    comparison_path = RESULTS_DIR / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    logger.info("Comparison table saved → %s", comparison_path)

    return trained_models, comparison_df
