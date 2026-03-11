# A Machine Learning Framework for Predicting Social Media Virality Using Researcher-Collected Instagram Metadata

## Project Overview

This repository contains the complete codebase for an MSc dissertation that develops an **explainable machine-learning framework** for predicting whether an Instagram post will go viral.  The study relies exclusively on **publicly available metadata** collected from Instagram, processed through a rigorous feature-engineering pipeline, and classified using interpretable, non-deep-learning models.

The project emphasises **reproducibility**, **ethical data collection**, and **model interpretability** — making it suitable for academic research and actionable for social-media marketing practitioners.

---

## Research Question

> *To what extent can traditional machine-learning classifiers, trained on researcher-collected Instagram metadata (textual, temporal, visual, and engagement features), predict post virality — and which features contribute most to the prediction?*

---

## Methodology

| Stage | Description |
|---|---|
| **Data Collection** | Ethical scraping of public Instagram post metadata using Instaloader; no personal identifiers stored. |
| **Feature Engineering** | Extraction of 20+ features across four categories: textual (sentiment, readability), temporal (hour, weekday), visual (brightness, colour histogram), and engagement (velocity, early ratio). |
| **Preprocessing** | Missing-value imputation, encoding, scaling, and stratified 80-20 train-test split. |
| **Model Training** | Random Forest, Gradient Boosting, and Support Vector Machine with GridSearchCV (5-fold CV). |
| **Evaluation** | Accuracy, Precision, Recall, F1-score, ROC-AUC, confusion matrices, and ROC curves. |
| **Interpretability** | SHAP global and local explanations, summary plots, and dependence plots. |

### Virality Definition

A post is labelled **viral (1)** if its engagement metric falls in the **top 20th percentile** of the collected dataset; otherwise it is labelled **not viral (0)**.

---

## Ethical Compliance

* **Public data only** – Only metadata from public Instagram profiles is collected.
* **No personal identifiers** – Usernames, profile pictures, and direct messages are never stored.
* **Rate-limit adherence** – The collection module enforces configurable delays to respect Instagram's terms of service.
* **Informed by institutional guidance** – The design follows standard university ethics-committee recommendations for social-media research.

---

## Project Structure

```
instagram_virality_project/
│
├── data/
│   ├── raw/               # Raw scraped CSV files
│   └── processed/         # Cleaned, feature-engineered datasets
│
├── notebooks/             # Exploratory data analysis notebooks
│
├── src/
│   ├── data_collection.py     # Ethical Instagram metadata scraping
│   ├── feature_engineering.py # Text, temporal, visual & engagement features
│   ├── preprocessing.py       # Cleaning, encoding, scaling, splitting
│   ├── models.py              # Model training with GridSearchCV
│   ├── evaluation.py          # Metrics computation & visualisation
│   ├── interpretability.py    # SHAP-based model explanations
│   └── utils.py               # Shared helpers & constants
│
├── results/               # Saved plots, tables, and reports
│
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── main.py                # End-to-end pipeline script
```

---

## How to Run

### 1. Clone or download

```bash
git clone https://github.com/pranvvvv/instagram-meta-data.git
cd instagram-meta-data
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
python -m textblob.download_corpora
python -c "import nltk; nltk.download('vader_lexicon')"
```

### 4. Collect data (optional — you may already have a CSV)

```bash
python -c "from src.data_collection import collect_profile_posts; collect_profile_posts('some_public_profile', max_posts=200)"
```

### 5. Run the full pipeline

```bash
python main.py
```

The script will:

1. Load the dataset from `data/raw/`
2. Engineer features
3. Preprocess data
4. Train and tune three classifiers
5. Evaluate and compare performance
6. Generate SHAP interpretability plots

All plots and metric tables are saved to the `results/` folder.

---

## Expected Outputs

| Output | Location |
|---|---|
| Cleaned dataset | `data/processed/features.csv` |
| Model comparison table | Console + `results/model_comparison.csv` |
| Confusion matrices | `results/confusion_matrix_*.png` |
| ROC curves | `results/roc_curves.png` |
| Feature importance chart | `results/feature_importance.png` |
| Engagement distribution | `results/engagement_distribution.png` |
| SHAP summary plot | `results/shap_summary.png` |
| SHAP dependence plot | `results/shap_dependence.png` |
| SHAP local explanation | `results/shap_local_explanation.png` |

---

## Dataset Assumptions

* **Size**: 800 – 1 200 public Instagram posts.
* **Time span**: Posts collected over a configurable date range.
* **No deep learning**: The study intentionally uses classical ML for interpretability.

---

## Citation

If you use this code in academic work, please cite:

```
Author (2026). A Machine Learning Framework for Predicting Social Media
Virality Using Researcher-Collected Instagram Metadata. MSc Dissertation,
[University Name].
```

---

## Licence

This project is provided for educational and research purposes only.  Use of Instagram data must comply with [Instagram's Terms of Use](https://help.instagram.com/581066165581870).
