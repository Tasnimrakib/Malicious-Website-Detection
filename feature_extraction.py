import re
import math
import concurrent.futures
from datetime import datetime
from urllib.parse import urlparse
import tldextract

# whois is optional (slow + rate-limited). If not installed or fails → domain_age = -1
try:
    import whois
    WHOIS_AVAILABLE = True
except ImportError:
    WHOIS_AVAILABLE = False


_executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)


def _whois_lookup(domain: str) -> int:
    w = whois.whois(domain)
    creation_date = w.creation_date
    if isinstance(creation_date, list):
        creation_date = creation_date[0] if creation_date else None
    if creation_date is None:
        return -1
    # Handle timezone-aware dates
    if creation_date.tzinfo is not None:
        creation_date = creation_date.replace(tzinfo=None)
    return max((datetime.now() - creation_date).days, 0)


def get_domain_age(domain: str, timeout: int = 5) -> int:
    """Return domain age in days. Returns -1 on failure or timeout."""
    if not WHOIS_AVAILABLE or not domain:
        return -1
    try:
        return _executor.submit(_whois_lookup, domain).result(timeout=timeout)
    except Exception:
        return -1


def calculate_entropy(text: str) -> float:
    if not text:
        return 0.0
    prob = [float(text.count(c)) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in prob if p > 0)


def extract_features(url: str, use_whois: bool = True) -> dict | None:
    """
    Extract lexical + host-based features from a URL.
    Returns dict of features or None if URL is invalid.

    use_whois=False skips the (slow) WHOIS lookup and leaves out the
    host-based features. Use this when training on large datasets.
    """
    if not isinstance(url, str) or len(url.strip()) < 4:
        return None

    url = url.strip()

    # Ensure scheme exists for urlparse
    if not url.startswith(("http://", "https://")):
        url_for_parse = "http://" + url
    else:
        url_for_parse = url

    try:
        parsed = urlparse(url_for_parse)
        ext = tldextract.extract(url)
        full_domain = parsed.netloc.lower()
        # Clean port if present
        if ":" in full_domain:
            full_domain = full_domain.split(":")[0]

        domain = f"{ext.domain}.{ext.suffix}" if ext.suffix else ext.domain
        if not domain:
            domain = full_domain
    except Exception:
        return None

    features = {}

    # ========== Lexical Features ==========
    features["url_length"] = len(url)
    features["domain_length"] = len(full_domain)
    features["path_length"] = len(parsed.path)
    features["query_length"] = len(parsed.query) if parsed.query else 0

    features["num_digits"] = sum(c.isdigit() for c in url)
    features["num_letters"] = sum(c.isalpha() for c in url)
    features["num_special"] = len(re.findall(r"[^a-zA-Z0-9]", url))

    features["num_dots"] = url.count(".")
    features["num_hyphens"] = url.count("-")
    features["num_underscores"] = url.count("_")
    features["num_slashes"] = url.count("/")
    features["num_question"] = url.count("?")
    features["num_equals"] = url.count("=")
    features["num_at"] = url.count("@")
    features["num_and"] = url.count("&")
    features["num_percent"] = url.count("%")
    features["num_hash"] = url.count("#")

    # Subdomains
    features["num_subdomains"] = len(ext.subdomain.split(".")) if ext.subdomain else 0

    # Binary flags
    features["has_ip"] = 1 if re.match(r"^\d{1,3}(\.\d{1,3}){3}$", full_domain) else 0
    features["has_https"] = 1 if parsed.scheme == "https" else 0
    features["has_www"] = 1 if full_domain.startswith("www.") else 0
    features["has_port"] = 1 if ":" in parsed.netloc else 0

    # Suspicious keywords (common in phishing)
    suspicious_keywords = [
        "login", "signin", "sign-in", "verify", "account", "update", "secure",
        "banking", "confirm", "password", "credential", "wallet", "support",
        "alert", "suspend", "limited", "unlock", "recovery"
    ]
    url_lower = url.lower()
    features["suspicious_words"] = sum(1 for word in suspicious_keywords if word in url_lower)

    # Entropy & ratios
    features["entropy"] = round(calculate_entropy(url), 4)
    features["digit_ratio"] = round(features["num_digits"] / max(len(url), 1), 4)
    features["special_ratio"] = round(features["num_special"] / max(len(url), 1), 4)

    # TLD related
    features["tld_length"] = len(ext.suffix) if ext.suffix else 0
    suspicious_tlds = {"tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link", "pw", "cc"}
    features["suspicious_tld"] = 1 if ext.suffix.lower() in suspicious_tlds else 0

    # ========== Host-based Features ==========
    if use_whois:
        age = get_domain_age(domain)
        features["domain_age_days"] = age
        features["is_short_lived"] = 1 if 0 <= age < 90 else 0
        features["is_very_new"] = 1 if 0 <= age < 30 else 0

    return features


# Quick test
if __name__ == "__main__":
    test_urls = [
        "https://www.google.com",
        "http://192.168.1.1/login",
        "https://secure-paypal-login.tk/verify/account",
        "https://github.com/login",
    ]
    for u in test_urls:
        feats = extract_features(u)
        print(f"\nURL: {u}")
        if feats:
            print(f"  url_length: {feats['url_length']}, domain_age: {feats['domain_age_days']}, suspicious_words: {feats['suspicious_words']}")
        else:
            print("  Failed to extract")
