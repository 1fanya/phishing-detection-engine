#!/usr/bin/env python3
"""Shared utility helpers for the Phishing Detection Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
from colorama import Fore, Style, init as colorama_init

# Initialise colorama for cross-platform colour support
colorama_init(autoreset=True)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_PATH = MODELS_DIR / "phishing_detector.pkl"
DEFAULT_DATASET_PATH = DATA_DIR / "dataset.csv"


def load_model(path: Path | None = None) -> tuple[Any, list[str]]:
    """Load a trained model bundle from disk.

    Args:
        path: Path to the ``.pkl`` file.  Defaults to
              ``models/phishing_detector.pkl``.

    Returns:
        A tuple of ``(model, feature_names)``.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    path = path or DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model not found at {path}.\n"
            "Run 'python src/train.py' first to train the model."
        )
    obj = joblib.load(path)
    # Support both bundle dict and raw model (backward compat)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"], obj.get("feature_names", [])
    # Legacy: raw model without feature names
    from src.feature_extractor import FeatureExtractor
    return obj, FeatureExtractor.FEATURE_NAMES


def print_phishing(text: str) -> None:
    """Print *text* in red (phishing verdict)."""
    print(f"{Fore.RED}{Style.BRIGHT}{text}{Style.RESET_ALL}")


def print_legitimate(text: str) -> None:
    """Print *text* in green (legitimate verdict)."""
    print(f"{Fore.GREEN}{Style.BRIGHT}{text}{Style.RESET_ALL}")


def print_info(text: str) -> None:
    """Print *text* in cyan (informational)."""
    print(f"{Fore.CYAN}{text}{Style.RESET_ALL}")


def print_warning(text: str) -> None:
    """Print *text* in yellow (warning)."""
    print(f"{Fore.YELLOW}{text}{Style.RESET_ALL}")
