#!/usr/bin/env python3
"""Feature engineering for phishing URL detection.

Extracts 20 numeric features from a given URL using only the URL string
itself (no network requests).  All methods are designed to handle
malformed or partial URLs gracefully.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from urllib.parse import urlparse, parse_qs
from typing import Dict


# Known URL‑shortening domains
SHORTENING_SERVICES: set[str] = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "adf.ly", "tiny.cc", "lnkd.in", "db.tt", "qr.ae",
    "rebrand.ly", "bl.ink", "short.io", "cutt.ly", "rb.gy",
}

# Suspicious top‑level domains commonly abused by phishing sites
SUSPICIOUS_TLDS: set[str] = {
    ".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".buzz",
    ".club", ".work", ".date", ".racing", ".win", ".bid", ".stream",
    ".download", ".link", ".click", ".icu", ".monster",
}

# Regex for IPv4 addresses
_IPV4_RE = re.compile(
    r"(?:^|(?<=[@/]))(?:\d{1,3}\.){3}\d{1,3}(?=[:/]|$)"
)
# Regex for IPv6 addresses (simplified — bracket notation in URLs)
_IPV6_RE = re.compile(r"\[[\da-fA-F:]+\]")


class FeatureExtractor:
    """Extract numeric features from a single URL string.

    Usage::

        fe = FeatureExtractor()
        features = fe.extract_all("https://example.com/path?q=1")
    """

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _safe_parse(url: str) -> tuple[str, str, str, str, str]:
        """Return (scheme, netloc, path, query, fragment) — never raises."""
        try:
            p = urlparse(url if "://" in url else f"http://{url}")
            return p.scheme, p.netloc, p.path, p.query, p.fragment
        except Exception:
            return "", "", "", "", ""

    @staticmethod
    def _domain(netloc: str) -> str:
        """Extract just the domain (strip port and userinfo)."""
        host = netloc.split("@")[-1].split(":")[0]
        return host.lower()

    @staticmethod
    def _shannon_entropy(text: str) -> float:
        """Compute Shannon entropy of *text*.

        Formula: −Σ p(x) log₂ p(x)
        """
        if not text:
            return 0.0
        freq = Counter(text)
        length = len(text)
        return -sum(
            (count / length) * math.log2(count / length)
            for count in freq.values()
        )

    # ── individual features ─────────────────────────────────────────────

    def url_length(self, url: str) -> int:
        """1. Total character count of the URL."""
        return len(url)

    def domain_length(self, url: str) -> int:
        """2. Length of the domain portion."""
        _, netloc, *_ = self._safe_parse(url)
        return len(self._domain(netloc))

    def path_length(self, url: str) -> int:
        """3. Length of the URL path."""
        _, _, path, *_ = self._safe_parse(url)
        return len(path)

    def num_dots(self, url: str) -> int:
        """4. Count of '.' characters."""
        return url.count(".")

    def num_hyphens(self, url: str) -> int:
        """5. Count of '-' characters."""
        return url.count("-")

    def num_underscores(self, url: str) -> int:
        """6. Count of '_' characters."""
        return url.count("_")

    def num_slashes(self, url: str) -> int:
        """7. Count of '/' characters."""
        return url.count("/")

    def num_query_params(self, url: str) -> int:
        """8. Count of query parameters."""
        _, _, _, query, _ = self._safe_parse(url)
        if not query:
            return 0
        try:
            return len(parse_qs(query, keep_blank_values=True))
        except Exception:
            return 0

    def num_fragments(self, url: str) -> int:
        """9. Count of '#' characters."""
        return url.count("#")

    def num_digits_in_domain(self, url: str) -> int:
        """10. Numeric characters in the domain."""
        _, netloc, *_ = self._safe_parse(url)
        return sum(c.isdigit() for c in self._domain(netloc))

    def has_ip_address(self, url: str) -> int:
        """11. Binary: URL contains an IP address instead of a domain name."""
        _, netloc, *_ = self._safe_parse(url)
        host = self._domain(netloc)
        if _IPV4_RE.search(host):
            return 1
        if _IPV6_RE.search(netloc):
            return 1
        return 0

    def has_at_symbol(self, url: str) -> int:
        """12. Binary: '@' present (common phishing trick)."""
        return int("@" in url)

    def has_double_slash_redirect(self, url: str) -> int:
        """13. Binary: '//' appears after the protocol portion."""
        # Find position after the initial "://"
        pos = url.find("://")
        if pos == -1:
            search = url
        else:
            search = url[pos + 3:]
        return int("//" in search)

    def uses_https(self, url: str) -> int:
        """14. Binary: URL starts with https."""
        return int(url.lower().startswith("https"))

    def uses_shortening_service(self, url: str) -> int:
        """15. Binary: domain matches a known URL shortener."""
        _, netloc, *_ = self._safe_parse(url)
        domain = self._domain(netloc)
        return int(domain in SHORTENING_SERVICES)

    def domain_entropy(self, url: str) -> float:
        """16. Shannon entropy of the domain string."""
        _, netloc, *_ = self._safe_parse(url)
        return round(self._shannon_entropy(self._domain(netloc)), 4)

    def path_entropy(self, url: str) -> float:
        """17. Shannon entropy of the path."""
        _, _, path, *_ = self._safe_parse(url)
        return round(self._shannon_entropy(path), 4)

    def has_suspicious_tld(self, url: str) -> int:
        """18. Binary: domain uses a suspicious TLD."""
        _, netloc, *_ = self._safe_parse(url)
        domain = self._domain(netloc)
        return int(any(domain.endswith(tld) for tld in SUSPICIOUS_TLDS))

    def subdomain_count(self, url: str) -> int:
        """19. Number of subdomains (e.g. a.b.example.com → 2)."""
        _, netloc, *_ = self._safe_parse(url)
        domain = self._domain(netloc)
        parts = [p for p in domain.split(".") if p]
        # domain.tld = 0 subdomains, sub.domain.tld = 1, etc.
        return max(0, len(parts) - 2)

    def longest_word_in_url(self, url: str) -> int:
        """20. Length of the longest alphabetic word in the URL."""
        words = re.split(r"[^a-zA-Z]+", url)
        return max((len(w) for w in words if w), default=0)

    # ── aggregate ────────────────────────────────────────────────────────

    def extract_all(self, url: str) -> Dict[str, float | int]:
        """Extract all 20 features and return them as a dictionary.

        Keys match the method names (also used as DataFrame column names).
        """
        return {
            "url_length": self.url_length(url),
            "domain_length": self.domain_length(url),
            "path_length": self.path_length(url),
            "num_dots": self.num_dots(url),
            "num_hyphens": self.num_hyphens(url),
            "num_underscores": self.num_underscores(url),
            "num_slashes": self.num_slashes(url),
            "num_query_params": self.num_query_params(url),
            "num_fragments": self.num_fragments(url),
            "num_digits_in_domain": self.num_digits_in_domain(url),
            "has_ip_address": self.has_ip_address(url),
            "has_at_symbol": self.has_at_symbol(url),
            "has_double_slash_redirect": self.has_double_slash_redirect(url),
            "uses_https": self.uses_https(url),
            "uses_shortening_service": self.uses_shortening_service(url),
            "domain_entropy": self.domain_entropy(url),
            "path_entropy": self.path_entropy(url),
            "has_suspicious_tld": self.has_suspicious_tld(url),
            "subdomain_count": self.subdomain_count(url),
            "longest_word_in_url": self.longest_word_in_url(url),
        }

    # Convenience: ordered feature names (matches extract_all key order)
    FEATURE_NAMES: list[str] = [
        "url_length", "domain_length", "path_length",
        "num_dots", "num_hyphens", "num_underscores", "num_slashes",
        "num_query_params", "num_fragments", "num_digits_in_domain",
        "has_ip_address", "has_at_symbol", "has_double_slash_redirect",
        "uses_https", "uses_shortening_service",
        "domain_entropy", "path_entropy",
        "has_suspicious_tld", "subdomain_count", "longest_word_in_url",
    ]


if __name__ == "__main__":
    # Quick sanity check
    fe = FeatureExtractor()
    for test_url in [
        "https://www.google.com",
        "http://192.168.1.1/secure-login/update-billing.php?id=82736",
        "http://bit.ly/2xYz3",
        "http://evil.example.tk/login@facebook.com",
    ]:
        print(f"\n{'─' * 60}")
        print(f"URL: {test_url}")
        feats = fe.extract_all(test_url)
        for k, v in feats.items():
            print(f"  {k:30s} = {v}")
