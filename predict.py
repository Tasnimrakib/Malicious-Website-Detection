"""
Predict whether a URL is Malicious or Benign, and explain why (TreeSHAP).
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from feature_extraction import extract_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
COLS_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")

# Set ENABLE_WHOIS=0 to skip the live WHOIS lookup (faster, e.g. on free hosting)
WHOIS_ENABLED = os.environ.get("ENABLE_WHOIS", "1") == "1"

FRIENDLY = {
    "url_length": "URL length", "domain_length": "Domain length",
    "path_length": "Path length", "query_length": "Query length",
    "num_digits": "Digits in URL", "num_letters": "Letters in URL",
    "num_special": "Special characters", "num_dots": "Dots (.)",
    "num_hyphens": "Hyphens (-)", "num_underscores": "Underscores (_)",
    "num_slashes": "Slashes (/)", "num_question": "Question marks (?)",
    "num_equals": "Equals signs (=)", "num_at": "@ symbols",
    "num_and": "Ampersands (&)", "num_percent": "Percent signs (%)",
    "num_hash": "Hash signs (#)", "num_subdomains": "Number of subdomains",
    "has_ip": "Uses IP address", "has_https": "Uses HTTPS",
    "has_www": "Starts with www", "has_port": "Has port number",
    "suspicious_words": "Suspicious keywords", "entropy": "URL randomness (entropy)",
    "digit_ratio": "Digit ratio", "special_ratio": "Special-character ratio",
    "tld_length": "TLD length", "suspicious_tld": "Suspicious TLD",
    "domain_age_days": "Domain age (days)", "is_short_lived": "Domain < 90 days old",
    "is_very_new": "Domain < 30 days old",
}


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(COLS_PATH):
        raise FileNotFoundError("Model not found. Please run src/train.py first.")
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(COLS_PATH)
    return model, feature_columns


def _model_needs_whois(feature_columns) -> bool:
    return "domain_age_days" in feature_columns


def predict_url(url: str, model=None, feature_columns=None):
    """
    Returns: (label, confidence_percent, features_dict)
    label = "Malicious" or "Benign"
    """
    if model is None or feature_columns is None:
        model, feature_columns = load_model()

    use_whois = WHOIS_ENABLED or _model_needs_whois(feature_columns)
    feats = extract_features(url, use_whois=use_whois)
    if feats is None:
        return "Invalid URL", 0.0, {}

    for col in feature_columns:
        if col not in feats:
            feats[col] = -1 if "age" in col else 0

    X = pd.DataFrame([feats])[feature_columns].fillna(-1)
    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    label = "Malicious" if pred == 1 else "Benign"
    confidence = float(max(proba) * 100)
    return label, confidence, feats


def explain_prediction(feats: dict, model, feature_columns, top_k: int = 6):
    """
    Per-URL explanation using XGBoost's built-in TreeSHAP (pred_contribs).
    Returns the top_k features as a list of dicts. impact > 0 pushes toward
    'Malicious', impact < 0 pushes toward 'Benign'. Returns [] on any failure.
    """
    try:
        import xgboost as xgb
        row = {c: feats.get(c, -1 if "age" in c else 0) for c in feature_columns}
        X = pd.DataFrame([row])[feature_columns].fillna(-1)
        contribs = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
        order = np.argsort(-np.abs(contribs))[:top_k]
        result = []
        for i in order:
            name = feature_columns[i]
            value = X.iloc[0, i]
            value = round(float(value), 3) if isinstance(value, (float, np.floating)) else int(value)
            result.append({
                "feature": name,
                "label": FRIENDLY.get(name, name),
                "value": value,
                "impact": float(contribs[i]),
                "direction": "malicious" if contribs[i] > 0 else "benign",
            })
        return result
    except Exception as e:
        print(f"[WARNING] Explanation failed: {e}")
        return []


def main():
    print("=" * 55)
    print("  Malicious Website Detection")
    print("=" * 55)

    try:
        model, feature_columns = load_model()
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        return

    while True:
        url = input("\nEnter URL (or 'quit' to exit): ").strip()
        if url.lower() in ("quit", "exit", "q"):
            break
        if not url:
            continue

        label, conf, feats = predict_url(url, model, feature_columns)

        print("-" * 55)
        print(f"  Result     : {label}")
        print(f"  Confidence : {conf:.2f}%")
        print(f"  Domain Age : {feats.get('domain_age_days', 'N/A')} days")
        print(f"  Suspicious words: {feats.get('suspicious_words', 0)}")
        print("  Why:")
        for e in explain_prediction(feats, model, feature_columns):
            print(f"    {e['label']} = {e['value']}  ({e['impact']:+.2f} -> {e['direction']})")
        print("-" * 55)


if __name__ == "__main__":
    main()
