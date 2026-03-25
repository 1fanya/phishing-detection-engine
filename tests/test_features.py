#!/usr/bin/env python3
"""Unit tests for the FeatureExtractor class.

Run with::

    python -m pytest tests/test_features.py -v
"""

from __future__ import annotations

import math

import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feature_extractor import FeatureExtractor


@pytest.fixture
def fe() -> FeatureExtractor:
    """Shared FeatureExtractor instance."""
    return FeatureExtractor()


# ─── Known phishing URL patterns ────────────────────────────────────────────

class TestPhishingPatterns:
    """Feature values for URLs that look like phishing."""

    def test_ip_address_url(self, fe: FeatureExtractor) -> None:
        url = "http://192.168.1.1/secure-login/update-billing.php?id=82736"
        feats = fe.extract_all(url)
        assert feats["has_ip_address"] == 1
        assert feats["uses_https"] == 0
        assert feats["num_query_params"] >= 1

    def test_at_symbol_url(self, fe: FeatureExtractor) -> None:
        url = "http://evil.com@legitimate-bank.com/login"
        feats = fe.extract_all(url)
        assert feats["has_at_symbol"] == 1

    def test_suspicious_tld(self, fe: FeatureExtractor) -> None:
        url = "http://free-prizes.xyz/claim-now"
        feats = fe.extract_all(url)
        assert feats["has_suspicious_tld"] == 1

    def test_shortening_service(self, fe: FeatureExtractor) -> None:
        url = "https://bit.ly/3xYz123"
        feats = fe.extract_all(url)
        assert feats["uses_shortening_service"] == 1

    def test_double_slash_redirect(self, fe: FeatureExtractor) -> None:
        url = "http://example.com//evil.com/login"
        feats = fe.extract_all(url)
        assert feats["has_double_slash_redirect"] == 1

    def test_many_subdomains(self, fe: FeatureExtractor) -> None:
        url = "http://a.b.c.d.evil.com/login"
        feats = fe.extract_all(url)
        assert feats["subdomain_count"] >= 3


# ─── Known legitimate URL patterns ──────────────────────────────────────────

class TestLegitimatePatterns:
    """Feature values for obviously legitimate URLs."""

    def test_google(self, fe: FeatureExtractor) -> None:
        feats = fe.extract_all("https://www.google.com")
        assert feats["uses_https"] == 1
        assert feats["has_ip_address"] == 0
        assert feats["has_at_symbol"] == 0
        assert feats["has_suspicious_tld"] == 0
        assert feats["uses_shortening_service"] == 0

    def test_github(self, fe: FeatureExtractor) -> None:
        feats = fe.extract_all("https://github.com/user/repo")
        assert feats["uses_https"] == 1
        assert feats["subdomain_count"] == 0
        assert feats["has_ip_address"] == 0

    def test_simple_domain(self, fe: FeatureExtractor) -> None:
        feats = fe.extract_all("https://example.com")
        assert feats["url_length"] == len("https://example.com")
        assert feats["num_dots"] == 1


# ─── Malformed URLs ─────────────────────────────────────────────────────────

class TestMalformedURLs:
    """Ensure the extractor never crashes on bad input."""

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "not-a-url",
            "://missing-scheme",
            "http://",
            "ftp://[invalid",
            None,  # type: ignore[arg-type]
            "   ",
            "http://<script>alert(1)</script>",
            "a" * 10_000,
        ],
    )
    def test_no_crash(self, fe: FeatureExtractor, bad_url: str) -> None:
        """extract_all must return a dict of numerics for any input."""
        try:
            feats = fe.extract_all(str(bad_url) if bad_url is not None else "")
        except Exception as exc:
            pytest.fail(f"extract_all crashed on {bad_url!r}: {exc}")
        assert isinstance(feats, dict)
        assert len(feats) == 20
        for val in feats.values():
            assert isinstance(val, (int, float))


# ─── Shannon entropy ────────────────────────────────────────────────────────

class TestShannonEntropy:
    """Verify the entropy calculation."""

    def test_uniform_distribution(self, fe: FeatureExtractor) -> None:
        # "ab" → each char 50% → entropy = 1.0
        assert abs(fe._shannon_entropy("ab") - 1.0) < 1e-6

    def test_single_char(self, fe: FeatureExtractor) -> None:
        # "aaaa" → entropy = 0
        assert fe._shannon_entropy("aaaa") == 0.0

    def test_empty_string(self, fe: FeatureExtractor) -> None:
        assert fe._shannon_entropy("") == 0.0

    def test_known_value(self, fe: FeatureExtractor) -> None:
        # "abcd" → 4 chars, each 25% → entropy = 2.0
        assert abs(fe._shannon_entropy("abcd") - 2.0) < 1e-6

    def test_higher_entropy(self, fe: FeatureExtractor) -> None:
        # More unique chars → higher entropy
        low = fe._shannon_entropy("aab")
        high = fe._shannon_entropy("abcdef")
        assert high > low


# ─── IP address detection ───────────────────────────────────────────────────

class TestIPDetection:
    """Verify IPv4 and IPv6 detection."""

    def test_ipv4_basic(self, fe: FeatureExtractor) -> None:
        assert fe.has_ip_address("http://192.168.1.1/path") == 1

    def test_ipv4_with_port(self, fe: FeatureExtractor) -> None:
        assert fe.has_ip_address("http://10.0.0.1:8080/page") == 1

    def test_ipv6_bracket(self, fe: FeatureExtractor) -> None:
        assert fe.has_ip_address("http://[2001:db8::1]/path") == 1

    def test_no_ip(self, fe: FeatureExtractor) -> None:
        assert fe.has_ip_address("https://www.google.com") == 0


# ─── Shortening service detection ───────────────────────────────────────────

class TestShorteningDetection:
    """Catch common URL shorteners."""

    @pytest.mark.parametrize(
        "short_url",
        [
            "https://bit.ly/abc123",
            "https://tinyurl.com/abc",
            "https://t.co/xyz",
            "https://goo.gl/abc",
            "https://ow.ly/abc",
        ],
    )
    def test_known_shorteners(self, fe: FeatureExtractor, short_url: str) -> None:
        assert fe.uses_shortening_service(short_url) == 1

    def test_normal_domain(self, fe: FeatureExtractor) -> None:
        assert fe.uses_shortening_service("https://www.google.com") == 0


# ─── Misc feature value checks ──────────────────────────────────────────────

class TestMiscFeatures:
    """Spot-check individual feature methods."""

    def test_url_length(self, fe: FeatureExtractor) -> None:
        url = "https://example.com/path"
        assert fe.url_length(url) == len(url)

    def test_num_dots(self, fe: FeatureExtractor) -> None:
        assert fe.num_dots("a.b.c.d") == 3

    def test_num_hyphens(self, fe: FeatureExtractor) -> None:
        assert fe.num_hyphens("http://my-phishing-site.com") == 2

    def test_longest_word(self, fe: FeatureExtractor) -> None:
        assert fe.longest_word_in_url("http://example.com/longpath") == len("longpath")

    def test_domain_length(self, fe: FeatureExtractor) -> None:
        assert fe.domain_length("https://example.com/path") == len("example.com")

    def test_path_length(self, fe: FeatureExtractor) -> None:
        assert fe.path_length("https://example.com/foo/bar") == len("/foo/bar")
