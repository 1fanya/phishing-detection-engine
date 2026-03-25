#!/usr/bin/env python3
"""Download the phishing detection dataset automatically.

Tries multiple public sources for URL-based phishing datasets.
If all downloads fail, generates a synthetic dataset from curated
URL patterns to ensure the pipeline always works.
"""

from __future__ import annotations

import io
import random
import sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import URLError

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Dataset sources — URL-based datasets with raw URL column
# ---------------------------------------------------------------------------
SOURCES = [
    {
        "name": "Kaggle Web Page Phishing Detection (mirror)",
        "url": "https://raw.githubusercontent.com/GregaVrbworking/phishing-dataset/main/dataset_phishing.csv",
        "format": "csv",
    },
    {
        "name": "Phishing & Legitimate URL dataset (GitHub)",
        "url": "https://raw.githubusercontent.com/Rohit-Rannavre/Dataset-for-Machine-Learning/main/phishing_site_urls.csv",
        "format": "csv",
    },
]

MANUAL_INSTRUCTIONS = """
╔══════════════════════════════════════════════════════════════════╗
║  External downloads failed — generating synthetic dataset.     ║
║                                                                ║
║  For a real-world dataset, download manually from:             ║
║  Kaggle Web Page Phishing Detection                            ║
║  https://www.kaggle.com/datasets/shashwatwork/                 ║
║  web-page-phishing-detection-dataset                           ║
║                                                                ║
║  Save as:  data/dataset.csv  (must have 'url' + 'label' cols) ║
╚══════════════════════════════════════════════════════════════════╝
"""


def _download(url: str, timeout: int = 60) -> bytes:
    """Download raw bytes from *url*."""
    req = Request(url, headers={"User-Agent": "PhishingDetectionEngine/1.0"})
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _load_csv(raw: bytes) -> pd.DataFrame:
    """Load CSV bytes into a DataFrame, normalising the label column."""
    df = pd.read_csv(io.BytesIO(raw), low_memory=False)

    # Common label column names across public datasets
    for col in ("status", "label", "Label", "phishing", "Result", "result", "CLASS_LABEL"):
        if col in df.columns:
            target = df[col]
            if target.dtype == object:
                mapping = {
                    "legitimate": 0, "legit": 0, "good": 0, "0": 0,
                    "phishing": 1, "phish": 1, "bad": 1, "1": 1,
                }
                df["label"] = target.str.lower().map(mapping).fillna(0).astype(int)
            else:
                df.rename(columns={col: "label"}, inplace=True)
                if df["label"].min() == -1:
                    df["label"] = df["label"].map(lambda x: 0 if x == 1 else 1)
            break

    # Normalise URL column name
    for col in ("url", "URL", "Url", "uri", "URI"):
        if col in df.columns and col != "url":
            df.rename(columns={col: "url"}, inplace=True)
            break

    return df


# ---------------------------------------------------------------------------
# Synthetic dataset generation
# ---------------------------------------------------------------------------

# Curated domain lists for realistic synthetic data
_LEGIT_DOMAINS = [
    "google.com", "youtube.com", "facebook.com", "amazon.com", "wikipedia.org",
    "twitter.com", "instagram.com", "linkedin.com", "reddit.com", "netflix.com",
    "microsoft.com", "apple.com", "github.com", "stackoverflow.com", "medium.com",
    "nytimes.com", "bbc.com", "cnn.com", "spotify.com", "dropbox.com",
    "slack.com", "zoom.us", "adobe.com", "salesforce.com", "shopify.com",
    "paypal.com", "ebay.com", "walmart.com", "target.com", "bestbuy.com",
    "chase.com", "bankofamerica.com", "wellsfargo.com", "capitalone.com",
    "airbnb.com", "booking.com", "expedia.com", "tripadvisor.com",
    "uber.com", "lyft.com", "doordash.com", "grubhub.com",
    "hulu.com", "twitch.tv", "discord.com", "telegram.org",
    "notion.so", "figma.com", "canva.com", "trello.com",
]

_LEGIT_PATHS = [
    "", "/", "/about", "/contact", "/help", "/login", "/signup",
    "/products", "/services", "/blog", "/news", "/careers",
    "/pricing", "/features", "/docs", "/api", "/support",
    "/search", "/settings", "/profile", "/dashboard",
    "/terms", "/privacy", "/faq",
]

_PHISH_DOMAINS_BASE = [
    "secure-login", "account-verify", "update-billing", "confirm-identity",
    "banking-secure", "paypal-verify", "amazon-security", "apple-id-check",
    "microsoft-alert", "google-security", "facebook-confirm", "netflix-update",
    "chase-secure", "wellsfargo-alert", "bankofamerica-verify",
    "login-secure", "verify-account", "auth-check", "security-update",
    "password-reset", "billing-update", "account-suspended",
]

_PHISH_TLDS = [".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".buzz", ".icu", ".click", ".monster"]

_PHISH_PATHS = [
    "/login.php", "/verify.html", "/secure/update", "/account/confirm",
    "/billing/update.php?id=", "/auth/verify?token=", "/reset-password",
    "/security-check/confirm", "/signin/validate", "/update-info.php",
    "/confirm.html?ref=", "/secure-login/index.php",
    "/wp-admin/login.php", "/client/verify/",
]


def _generate_synthetic_dataset(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate a synthetic dataset of phishing + legitimate URLs.

    The URLs are designed to have realistic feature distributions so that
    the trained model generalises well to real-world URLs.
    """
    rng = random.Random(seed)
    urls: list[str] = []
    labels: list[int] = []

    n_legit = n_samples // 2
    n_phish = n_samples - n_legit

    # ── Generate legitimate URLs ─────────────────────────────────────────
    for _ in range(n_legit):
        domain = rng.choice(_LEGIT_DOMAINS)
        # Occasionally add www. or a subdomain
        r = rng.random()
        if r < 0.3:
            domain = "www." + domain
        elif r < 0.4:
            domain = rng.choice(["blog", "docs", "help", "mail", "app"]) + "." + domain

        path = rng.choice(_LEGIT_PATHS)

        # Most legit sites use HTTPS
        scheme = "https" if rng.random() < 0.9 else "http"

        # Occasionally add query params
        query = ""
        if rng.random() < 0.2:
            query = "?" + rng.choice(["q=search", "page=1", "ref=home", "lang=en", "id=" + str(rng.randint(1, 999))])

        urls.append(f"{scheme}://{domain}{path}{query}")
        labels.append(0)

    # ── Generate phishing URLs ───────────────────────────────────────────
    for _ in range(n_phish):
        strategy = rng.random()

        if strategy < 0.25:
            # Strategy 1: IP address URL
            ip = f"{rng.randint(1,255)}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}"
            path = rng.choice(_PHISH_PATHS)
            query = str(rng.randint(10000, 99999)) if "=" in path else ""
            urls.append(f"http://{ip}{path}{query}")

        elif strategy < 0.50:
            # Strategy 2: Suspicious TLD + phishing-like domain
            base = rng.choice(_PHISH_DOMAINS_BASE)
            tld = rng.choice(_PHISH_TLDS)
            # Add random subdomain noise
            subdomains = ".".join(
                rng.choice(["secure", "login", "auth", "mail", "cdn", "api", "www",
                            "accounts", "my", "portal"])
                for _ in range(rng.randint(0, 3))
            )
            domain = f"{subdomains}.{base}{tld}" if subdomains else f"{base}{tld}"
            path = rng.choice(_PHISH_PATHS)
            query = str(rng.randint(10000, 99999)) if "=" in path else ""
            urls.append(f"http://{domain}{path}{query}")

        elif strategy < 0.70:
            # Strategy 3: Legitimate-looking domain with @ trick
            legit = rng.choice(_LEGIT_DOMAINS)
            evil = rng.choice(_PHISH_DOMAINS_BASE) + rng.choice([".com", ".net", ".org"])
            path = rng.choice(_PHISH_PATHS)
            urls.append(f"http://{legit}@{evil}{path}")

        elif strategy < 0.85:
            # Strategy 4: URL shortener
            shortener = rng.choice(["bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly"])
            code = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz0123456789", k=rng.randint(5, 8)))
            urls.append(f"https://{shortener}/{code}")

        else:
            # Strategy 5: Long, obfuscated URL with many subdomains
            parts = [rng.choice(["secure", "login", "verify", "update", "auth", "confirm"])
                     for _ in range(rng.randint(3, 6))]
            base = rng.choice(_PHISH_DOMAINS_BASE)
            tld = rng.choice([".com", ".net"] + _PHISH_TLDS)
            domain = ".".join(parts) + "." + base + tld
            path = rng.choice(_PHISH_PATHS)
            # Add lots of query params
            params = "&".join(
                f"{rng.choice(['id', 'token', 'ref', 'sess', 'uid', 'hash'])}="
                f"{''.join(rng.choices('abcdef0123456789', k=rng.randint(8, 32)))}"
                for _ in range(rng.randint(2, 5))
            )
            urls.append(f"http://{domain}{path}?{params}")

        labels.append(1)

    df = pd.DataFrame({"url": urls, "label": labels})
    # Shuffle
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Main download logic
# ---------------------------------------------------------------------------

def download_dataset() -> Path:
    """Try each source and return the path to the saved CSV."""
    dest = DATA_DIR / "dataset.csv"

    if dest.exists():
        df = pd.read_csv(dest, nrows=5)
        if "url" in df.columns:
            print(f"[✓] Dataset already exists at {dest}")
            df_full = pd.read_csv(dest)
            _print_stats(df_full)
            return dest
        else:
            print("[!] Existing dataset has no URL column — re-downloading …")
            dest.unlink()

    # Try external sources
    for src in SOURCES:
        print(f"[->] Trying: {src['name']} ...")
        try:
            raw = _download(src["url"])
        except (URLError, TimeoutError, OSError) as exc:
            print(f"    ✗ Download failed: {exc}")
            continue

        try:
            df = _load_csv(raw)
        except Exception as exc:
            print(f"    ✗ Parse failed: {exc}")
            continue

        if df.empty or "label" not in df.columns:
            print("    ✗ Dataset parsed but missing 'label' column")
            continue

        if "url" not in df.columns:
            print("    ✗ Dataset has no 'url' column — skipping")
            continue

        df = df[["url", "label"]]
        df.to_csv(dest, index=False)
        print(f"[✓] Saved to {dest}")
        _print_stats(df)
        return dest

    # All external sources failed — generate synthetic dataset
    print(MANUAL_INSTRUCTIONS)
    print("[->] Generating synthetic dataset (10,000 URLs) …")
    df = _generate_synthetic_dataset(n_samples=10000)
    df.to_csv(dest, index=False)
    print(f"[✓] Synthetic dataset saved to {dest}")
    _print_stats(df)
    return dest


def _print_stats(df: pd.DataFrame) -> None:
    """Print basic dataset statistics."""
    print(f"\n{'─' * 40}")
    print(f"  Total samples : {len(df):,}")
    if "label" in df.columns:
        counts = df["label"].value_counts()
        legit = counts.get(0, 0)
        phish = counts.get(1, 0)
        print(f"  Legitimate    : {legit:,}  ({legit / len(df) * 100:.1f}%)")
        print(f"  Phishing      : {phish:,}  ({phish / len(df) * 100:.1f}%)")
    if "url" in df.columns:
        print(f"  Has URL column: ✓")
        print(f"  Sample URL    : {df['url'].iloc[0]}")
    print(f"{'─' * 40}\n")


if __name__ == "__main__":
    download_dataset()
