# Misinformation Stance Detection (FNC-1)

A machine learning pipeline for stance detection using the Fake News Challenge Stage 1 (FNC-1) dataset, built in Jupyter Notebook for computational journalism research workflows.

## Project Goal

Predict the stance of a headline toward a news article body using four classes:

- agree
- disagree
- discuss
- unrelated

This repository currently implements a baseline feature-engineering + gradient boosting workflow.

## Dataset

This project uses the FNC-1 training files:

- `data/train_stances.csv`
  - columns: `Headline`, `Body ID`, `Stance`
- `data/train_bodies.csv`
  - columns: `Body ID`, `articleBody`

The two files are merged on `Body ID`.

## Repository Structure

- `stance_detection_pipeline.ipynb`: end-to-end notebook (ingestion, feature engineering, training, evaluation)
- `data/train_stances.csv`: FNC-1 stance labels
- `data/train_bodies.csv`: FNC-1 article bodies
- `requirements.txt`: Python dependencies
- `.gitignore`: files and folders excluded from git

## Pipeline Overview

The notebook contains three core stages:

1. Data ingestion and merge
   - Load both FNC-1 CSVs with pandas
   - Merge on `Body ID`
   - Visualize class imbalance

2. Feature engineering
   - Word overlap features between headline and article body
   - TF-IDF vectorization (shared vocabulary)
   - Row-wise cosine similarity between headline/body vectors

3. Modeling and evaluation
   - Label encoding for `Stance`
   - 80/20 train-test split with stratification
   - `XGBClassifier` multiclass training
   - `classification_report` and confusion matrix visualization

## Setup

### 1) Create and activate a virtual environment (recommended)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

### 3) Launch notebook

```powershell
jupyter notebook
```

Then open `stance_detection_pipeline.ipynb` and run cells in order.

## Notes on Current Baseline

- The current model uses only two engineered numeric features:
  - `word_overlap_pct`
  - `tfidf_cosine_similarity`
- This is a strong starting point for interpretable experimentation, but not yet a full production-grade stance detector.

## Suggested Next Steps

- Add lexical and semantic features (n-gram overlap, polarity mismatch, negation, embeddings)
- Handle class imbalance (class weights, sampling, focal losses, thresholding)
- Add cross-validation and hyperparameter optimization
- Track experiments and metrics by run
- Export trained artifacts for reproducibility

## License

Add a license file if you plan to share or reuse this code publicly.
