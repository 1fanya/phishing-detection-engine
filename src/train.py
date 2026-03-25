#!/usr/bin/env python3
"""Train phishing detection models, evaluate, and save the best one.

Usage::

    python src/train.py [--data path/to/dataset.csv] [--output models/model.pkl]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Local imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.feature_extractor import FeatureExtractor
from src.utils import (
    DEFAULT_DATASET_PATH,
    DEFAULT_MODEL_PATH,
    MODELS_DIR,
    print_info,
    print_legitimate,
    print_phishing,
    print_warning,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the phishing detection model."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the dataset CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Where to save the trained model (.pkl).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------

def _extract_features(df: pd.DataFrame, url_col: str | None = None) -> pd.DataFrame:
    """Extract features for every row in *df*.

    If the dataset already contains pre-computed numeric features (no URL
    column), return the feature columns directly.
    """
    fe = FeatureExtractor()

    # Try to find a URL column
    if url_col is None:
        for candidate in ("url", "URL", "Url", "uri", "URI"):
            if candidate in df.columns:
                url_col = candidate
                break

    if url_col and url_col in df.columns:
        print_info(f"Extracting features from '{url_col}' column …")
        records: list[dict] = []
        total = len(df)
        for idx, url in enumerate(df[url_col]):
            records.append(fe.extract_all(str(url)))
            if (idx + 1) % 2000 == 0 or idx + 1 == total:
                pct = (idx + 1) / total * 100
                print(f"  [{idx + 1:>{len(str(total))}}/{total}] {pct:5.1f}%", end="\r")
        print()
        return pd.DataFrame(records)

    # If no URL column, assume features are pre-computed —
    # use all numeric columns except 'label'
    print_info("No URL column found — using pre-computed numeric features.")
    feature_cols = [c for c in df.columns if c != "label" and df[c].dtype in ("int64", "float64", "int32", "float32")]
    return df[feature_cols].copy()


# ---------------------------------------------------------------------------
# Model definitions
# ---------------------------------------------------------------------------

def _get_models() -> list[tuple[str, Any]]:
    """Return a list of (name, estimator) tuples to train & compare."""
    models: list[tuple[str, Any]] = [
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]

    # Gradient Boosting — prefer XGBoost if available
    try:
        from xgboost import XGBClassifier

        models.append((
            "Gradient Boosting (XGB)",
            XGBClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                n_jobs=-1,
                eval_metric="logloss",
                verbosity=0,
            ),
        ))
    except ImportError:
        models.append((
            "Gradient Boosting",
            GradientBoostingClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
            ),
        ))

    models.append((
        "Logistic Regression",
        LogisticRegression(max_iter=1000, random_state=42),
    ))
    return models


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def _print_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(f"  {'':>12} Pred Legit   Pred Phish")
    print(f"  {'True Legit':>12}    {cm[0][0]:<10}   {cm[0][1]}")
    print(f"  {'True Phish':>12}    {cm[1][0]:<10}   {cm[1][1]}")


def _print_comparison_table(results: list[dict]) -> None:
    print("\n" + "═" * 72)
    print(f"  {'Model':<28} {'Accuracy':>8}  {'Precision':>9}  {'Recall':>6}  {'F1':>6}")
    print("  " + "─" * 66)
    for r in results:
        print(
            f"  {r['name']:<28} {r['accuracy']:>8.4f}  "
            f"{r['precision']:>9.4f}  {r['recall']:>6.4f}  {r['f1']:>6.4f}"
        )
    print("═" * 72)


def _save_feature_importance(
    model: RandomForestClassifier,
    feature_names: list[str],
    dest: Path,
) -> None:
    """Save a bar chart of the top-10 feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]

    top_names = [feature_names[i] for i in indices]
    top_scores = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=top_scores, y=top_names, hue=top_names, palette="viridis", ax=ax, legend=False)
    ax.set_xlabel("Importance Score")
    ax.set_title("Top 10 Feature Importances — Random Forest")
    plt.tight_layout()
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    print_info(f"Feature importance chart saved → {dest}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    # 1. Load dataset
    print_info(f"Loading dataset from {args.data} …")
    if not args.data.exists():
        print_warning(
            f"Dataset not found at {args.data}.\n"
            "Run 'python data/download_dataset.py' first."
        )
        sys.exit(1)

    df = pd.read_csv(args.data)
    print(f"  Loaded {len(df):,} samples with {len(df.columns)} columns.\n")

    # 2. Extract features
    print_info("Extracting features …")
    X = _extract_features(df)
    y = df["label"].values

    feature_names = list(X.columns)
    print(f"  Feature matrix shape: {X.shape}\n")

    # Handle any NaN / Inf
    X = X.fillna(0).replace([np.inf, -np.inf], 0)

    # 3. Train/test split
    print_info("Splitting data (80 / 20, stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}\n")

    # Scale for LR
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Train & evaluate all models
    models = _get_models()
    results: list[dict] = []
    primary_model = None

    for name, estimator in models:
        print_info(f"Training {name} …")
        t0 = time.time()

        # Logistic Regression works better on scaled data
        if "Logistic" in name:
            estimator.fit(X_train_scaled, y_train)
            y_pred = estimator.predict(X_test_scaled)
        else:
            estimator.fit(X_train, y_train)
            y_pred = estimator.predict(X_test)

        elapsed = time.time() - t0

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        results.append({
            "name": name,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        })

        print(f"  Done in {elapsed:.1f}s — Accuracy: {acc:.4f}")

        # Detailed report for the primary model
        if "Random Forest" in name:
            primary_model = estimator
            print("\n" + classification_report(
                y_test, y_pred, target_names=["Legitimate", "Phishing"]
            ))
            _print_confusion_matrix(y_test, y_pred)

            # Top-10 features
            importances = estimator.feature_importances_
            top_idx = np.argsort(importances)[::-1][:10]
            print("\nTop 10 Most Important Features:")
            for rank, i in enumerate(top_idx, 1):
                print(f"  {rank:>2}. {feature_names[i]:<30s} {importances[i]:.4f}")

    # 5. Comparison table
    _print_comparison_table(results)

    # 6. Save primary model (bundled with feature names for prediction)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "model": primary_model,
        "feature_names": feature_names,
    }
    joblib.dump(model_bundle, args.output)
    print_legitimate(f"\n✓ Model saved → {args.output}")

    # 7. Feature importance chart
    chart_path = MODELS_DIR / "feature_importance.png"
    _save_feature_importance(primary_model, feature_names, chart_path)

    print_legitimate("\n✓ Training complete!")


if __name__ == "__main__":
    main()
