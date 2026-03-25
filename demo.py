#!/usr/bin/env python3
"""Interactive CLI demo for the AI Phishing Detection Engine.

Loads the pre-trained model and lets the user analyse URLs interactively.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.feature_extractor import FeatureExtractor
from src.predict import predict_url, display_result
from src.utils import load_model, print_info, print_warning, DEFAULT_MODEL_PATH


def main() -> None:
    """Run the interactive demo loop."""
    # Load model
    print_info("\n=== AI Phishing Detection Engine ===\n")
    try:
        model, feature_names = load_model()
    except FileNotFoundError:
        print_warning(
            "No trained model found.\n"
            "Run 'python src/train.py' first to train the model."
        )
        sys.exit(1)

    extractor = FeatureExtractor()

    # Try to show training stats
    n_estimators = getattr(model, "n_estimators", "?")
    print(f"Model: Random Forest ({n_estimators} trees)")

    print("Type a URL to analyse, or 'quit' to exit.\n")

    while True:
        try:
            url = input("> ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! 👋")
            break

        if not url:
            continue
        if url.lower() in ("quit", "exit", "q"):
            print("\nGoodbye! 👋")
            break

        try:
            result = predict_url(url, model, extractor, feature_names)
            display_result(result)
        except Exception as exc:
            print_warning(f"Error analysing URL: {exc}")


if __name__ == "__main__":
    main()
