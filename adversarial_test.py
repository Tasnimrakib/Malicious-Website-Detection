"""
Simple evasion test: modify known-malicious URLs the way an attacker might and
measure how many the model still detects (detection rate = recall on malicious).

Usage:
    python src/adversarial_test.py

Needs models/test_set.csv (created by train.py) and the saved models.
Result is saved to models/adversarial_results.json (use it in the paper).
"""

import os
import re
import sys
import json
import joblib
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_utils import build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")

SUSPICIOUS_WORDS = ["login", "signin", "verify", "account", "update", "secure", "banking",
                    "confirm", "password", "credential", "wallet", "support", "alert",
                    "suspend", "limited", "unlock", "recovery"]


def _split(url):
    m = re.match(r"^(https?://)?([^/?#]*)(.*)$", url.strip(), flags=re.I)
    return (m.group(1) or ""), m.group(2), m.group(3)


def add_www(url):
    scheme, host, rest = _split(url)
    return url if host.lower().startswith("www.") else f"{scheme}www.{host}{rest}"


def force_https(url):
    scheme, host, rest = _split(url)
    return f"https://{host}{rest}"


def digit_substitution(url):  # o->0, l->1 in the host (typosquatting style)
    scheme, host, rest = _split(url)
    return scheme + host.replace("o", "0").replace("l", "1") + rest


def hyphen_insertion(url):  # paypal.com -> pay-pal.com
    scheme, host, rest = _split(url)
    parts = host.split(".")
    if parts and len(parts[0]) > 3:
        mid = len(parts[0]) // 2
        parts[0] = parts[0][:mid] + "-" + parts[0][mid:]
    return scheme + ".".join(parts) + rest


def benign_padding(url):  # long harmless-looking path to dilute lexical signals
    return url.rstrip("/") + "/index.html?ref=home&lang=en&page=1"


def remove_keywords(url):  # sanitisation: strip suspicious words
    out = url
    for w in SUSPICIOUS_WORDS:
        out = re.sub(w, "", out, flags=re.I)
    return out


ATTACKS = {
    "add_www": add_www,
    "force_https": force_https,
    "digit_substitution": digit_substitution,
    "hyphen_insertion": hyphen_insertion,
    "benign_padding": benign_padding,
    "remove_keywords": remove_keywords,
}


def detection_rate(model, columns, urls):
    X, _, _ = build_features(urls, [1] * len(urls), use_whois=False, desc="  features")
    X = X.reindex(columns=columns, fill_value=-1).fillna(-1)
    return float(model.predict(X).mean())


def main():
    test_path = os.path.join(MODEL_DIR, "test_set.csv")
    if not os.path.exists(test_path):
        print("[ERROR] models/test_set.csv not found. Run train.py first.")
        sys.exit(1)

    columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    models = {"XGBoost": joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))}
    rf_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    if os.path.exists(rf_path):
        models["RandomForest"] = joblib.load(rf_path)

    df = pd.read_csv(test_path)
    malicious = df[df["label"] == 1]["url"].astype(str).tolist()[:2000]
    print(f"Testing {len(malicious)} held-out malicious URLs")

    results = {}
    for name, model in models.items():
        results[name] = {"original": round(detection_rate(model, columns, malicious), 4)}
    for attack, fn in ATTACKS.items():
        modified = [fn(u) for u in malicious]
        print(f"\nAttack: {attack}")
        for name, model in models.items():
            results[name][attack] = round(detection_rate(model, columns, modified), 4)

    table = pd.DataFrame(results)
    print("\nDETECTION RATE ON MALICIOUS URLS (higher = more robust)")
    print(table.to_string())

    with open(os.path.join(MODEL_DIR, "adversarial_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
