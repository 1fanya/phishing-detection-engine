#!/usr/bin/env python3
"""Predict whether URLs are phishing or legitimate.

Usage::

    python src/predict.py <url>
    python src/predict.py --file urls.txt
    python src/predict.py --batch urls.csv --output results.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.feature_extractor import FeatureExtractor
from src.utils import (
    DEFAULT_MODEL_PATH,
    load_model,
    print_info,
    print_legitimate,
    print_phishing,
    print_warning,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict phishing vs. legitimate for URLs."
    )
    parser.add_argument("url", nargs="?", help="Single URL to classify.")
    parser.add_argument(
        "--file",
        type=Path,
        help="Text file with one URL per line.",
    )
    parser.add_argument(
        "--batch",
        type=Path,
        help="CSV file with a 'url' column.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination CSV for batch results.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained model (.pkl).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Prediction logic
# ---------------------------------------------------------------------------

def predict_url(
    url: str,
    model: Any,
    extractor: FeatureExtractor,
    feature_names: list[str],
) -> dict:
    """Run prediction on a single URL.

    Returns a dict with keys: url, label, confidence, top_features.
    """
    features = extractor.extract_all(url)
    X = pd.DataFrame([features])[feature_names]

    proba = model.predict_proba(X)[0]
    pred_class = int(np.argmax(proba))
    confidence = float(proba[pred_class]) * 100

    # Top-3 contributing features (by global importance × feature value rank)
    importances = model.feature_importances_
    feat_values = X.values[0]
    contrib = importances * np.abs(feat_values)
    top_idx = np.argsort(contrib)[::-1][:3]
    top_features = [
        (feature_names[i], round(float(feat_values[i]), 2))
        for i in top_idx
    ]

    return {
        "url": url,
        "label": "PHISHING" if pred_class == 1 else "LEGITIMATE",
        "confidence": round(confidence, 1),
        "top_features": top_features,
    }


def display_result(result: dict) -> None:
    """Pretty-print a single prediction result."""
    url = result["url"]
    label = result["label"]
    conf = result["confidence"]
    top = result["top_features"]

    signals = ", ".join(f"{name} ({val})" for name, val in top)

    print(f"\nURL: {url}")
    if label == "PHISHING":
        print_phishing(f"Verdict: 🔴 PHISHING ({conf}% confidence)")
    else:
        print_legitimate(f"Verdict: 🟢 LEGITIMATE ({conf}% confidence)")
    print(f"Key signals: {signals}\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = _parse_args()

    if not args.url and not args.file and not args.batch:
        print_warning("Provide a URL, --file, or --batch argument. Use -h for help.")
        sys.exit(1)

    # Load model
    try:
        model, feature_names = load_model(args.model)
    except FileNotFoundError as exc:
        print_warning(str(exc))
        sys.exit(1)

    extractor = FeatureExtractor()

    # ── Single URL ───────────────────────────────────────────────────────
    if args.url:
        result = predict_url(args.url, model, extractor, feature_names)
        display_result(result)
        return

    # ── File mode (one URL per line) ─────────────────────────────────────
    if args.file:
        if not args.file.exists():
            print_warning(f"File not found: {args.file}")
            sys.exit(1)
        urls = [
            line.strip()
            for line in args.file.read_text().splitlines()
            if line.strip()
        ]
        print_info(f"Predicting {len(urls)} URLs from {args.file} …\n")
        for url in urls:
            result = predict_url(url, model, extractor, feature_names)
            display_result(result)
        return

    # ── Batch CSV mode ───────────────────────────────────────────────────
    if args.batch:
        if not args.batch.exists():
            print_warning(f"File not found: {args.batch}")
            sys.exit(1)

        df = pd.read_csv(args.batch)
        url_col = None
        for c in ("url", "URL", "Url", "uri"):
            if c in df.columns:
                url_col = c
                break
        if url_col is None:
            print_warning("CSV must contain a 'url' column.")
            sys.exit(1)

        print_info(f"Batch predicting {len(df)} URLs …")
        results = []
        for idx, url in enumerate(df[url_col]):
            r = predict_url(str(url), model, extractor, feature_names)
            results.append(r)
            if (idx + 1) % 500 == 0:
                print(f"  [{idx + 1}/{len(df)}]")

        out_df = pd.DataFrame([
            {"url": r["url"], "prediction": r["label"], "confidence": r["confidence"]}
            for r in results
        ])

        dest = args.output or Path("results.csv")
        out_df.to_csv(dest, index=False)
        print_legitimate(f"\n✓ Results saved → {dest}")


if __name__ == "__main__":
    main()
