"""
Titanic Passenger Survival - Machine Learning Training Pipeline
-----------------------------------------------------------------
Loads the Titanic dataset, cleans missing values, encodes categorical
features, trains a Random Forest Classifier, evaluates performance,
and persists the trained model bundle to model.joblib.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# Configure structured console logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
MODEL_PATH = BASE_DIR / "model.joblib"

# Exact feature schema and categorical encoding used in both training and inference
FEATURE_ORDER: List[str] = ["Pclass", "Sex", "Age", "Fare"]
TARGET_COLUMN: str = "Survived"
SEX_MAPPING: Dict[str, int] = {"female": 0, "male": 1}


def load_dataset(csv_path: Path) -> pd.DataFrame:
    """Load and validate the Titanic CSV dataset."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            "Ensure 'data/titanic.csv' exists before running training."
        )

    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file at '{csv_path}': {exc}") from exc

    if df.empty:
        raise ValueError(f"Dataset at '{csv_path}' is empty.")

    required_columns = set(FEATURE_ORDER + [TARGET_COLUMN])
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required columns: {sorted(missing_columns)}"
        )

    logger.info("Loaded dataset with %d rows and %d columns.", len(df), df.shape[1])
    return df


def preprocess_and_split(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Clean dataset, encode categorical variables, split train/test sets,
    and fit median imputations strictly on the training split to prevent leakage.
    """
    # Select target and required features
    working_df = df[FEATURE_ORDER + [TARGET_COLUMN]].copy()

    # Drop rows with missing target or invalid target values
    working_df = working_df.dropna(subset=[TARGET_COLUMN, "Pclass", "Sex"])
    working_df[TARGET_COLUMN] = working_df[TARGET_COLUMN].astype(int)

    # Normalize and encode Sex column
    working_df["Sex"] = (
        working_df["Sex"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(SEX_MAPPING)
    )
    unmapped_sex_count = working_df["Sex"].isna().sum()
    if unmapped_sex_count > 0:
        logger.warning("Dropping %d rows with unrecognized Sex values.", unmapped_sex_count)
        working_df = working_df.dropna(subset=["Sex"])

    working_df["Sex"] = working_df["Sex"].astype(int)
    working_df["Pclass"] = pd.to_numeric(working_df["Pclass"], errors="coerce")
    working_df["Age"] = pd.to_numeric(working_df["Age"], errors="coerce")
    working_df["Fare"] = pd.to_numeric(working_df["Fare"], errors="coerce")
    working_df = working_df.dropna(subset=["Pclass"]).copy()
    working_df["Pclass"] = working_df["Pclass"].astype(int)

    # Enforce exact feature ordering before splitting
    X = working_df[FEATURE_ORDER].copy()
    y = working_df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Compute imputation medians strictly from the training split
    age_median = float(X_train["Age"].median())
    fare_median = float(X_train["Fare"].median())
    imputation_medians = {"Age": age_median, "Fare": fare_median}

    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["Age"] = X_train["Age"].fillna(age_median)
    X_train["Fare"] = X_train["Fare"].fillna(fare_median)
    X_test["Age"] = X_test["Age"].fillna(age_median)
    X_test["Fare"] = X_test["Fare"].fillna(fare_median)

    # Final verification of column order
    X_train = X_train[FEATURE_ORDER]
    X_test = X_test[FEATURE_ORDER]

    logger.info(
        "Split complete: %d training samples, %d testing samples (Age median=%.2f, Fare median=%.2f).",
        len(X_train),
        len(X_test),
        age_median,
        fare_median,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "imputation_medians": imputation_medians,
    }


def train_and_evaluate(split_data: Dict[str, Any]) -> Dict[str, Any]:
    """Train RandomForestClassifier and compute evaluation metrics."""
    X_train = split_data["X_train"]
    X_test = split_data["X_test"]
    y_train = split_data["y_train"]
    y_test = split_data["y_test"]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }

    feature_importances = {
        feature: float(importance)
        for feature, importance in zip(FEATURE_ORDER, model.feature_importances_)
    }

    logger.info("Evaluation Accuracy : %.4f", metrics["accuracy"])
    logger.info("Evaluation Precision: %.4f", metrics["precision"])
    logger.info("Evaluation Recall   : %.4f", metrics["recall"])
    logger.info("Evaluation F1-Score : %.4f", metrics["f1_score"])
    logger.info("Evaluation ROC-AUC  : %.4f", metrics["roc_auc"])
    logger.info("\nClassification Report:\n%s", classification_report(y_test, y_pred))

    return {
        "model": model,
        "metrics": metrics,
        "feature_importances": feature_importances,
    }


def save_artifact(
    model_results: Dict[str, Any],
    imputation_medians: Dict[str, float],
    output_path: Path,
) -> None:
    """Persist trained model, exact feature order, and metadata via Joblib."""
    artifact = {
        "model": model_results["model"],
        "feature_names": FEATURE_ORDER,
        "sex_mapping": SEX_MAPPING,
        "imputation_medians": imputation_medians,
        "metrics": model_results["metrics"],
        "feature_importances": model_results["feature_importances"],
        "metadata": {
            "model_type": "RandomForestClassifier",
            "n_estimators": 200,
            "max_depth": 8,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
        },
    }

    joblib.dump(artifact, output_path, compress=3)
    logger.info("Saved trained model artifact to '%s'.", output_path)

    # Verify round-trip load and inference
    loaded = joblib.load(output_path)
    sample_df = pd.DataFrame(
        [[1, 0, 29.0, 75.0]],
        columns=loaded["feature_names"],
    )
    proba = loaded["model"].predict_proba(sample_df)[0]
    logger.info(
        "Verification inference succeeded (sample survival probability = %.2f%%).",
        proba[1] * 100.0,
    )


def main() -> int:
    """Execute the end-to-end training pipeline."""
    try:
        df = load_dataset(DATA_PATH)
        split_data = preprocess_and_split(df)
        model_results = train_and_evaluate(split_data)
        save_artifact(model_results, split_data["imputation_medians"], MODEL_PATH)
        return 0
    except Exception as exc:
        logger.error("Training pipeline failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
