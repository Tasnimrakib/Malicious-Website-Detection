"""
Predict whether a URL is Malicious or Benign
"""

import os
import sys
import joblib
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from feature_extraction import extract_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "xgb_model.pkl")
COLS_PATH = os.path.join(BASE_DIR, "models", "feature_columns.pkl")


def load_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(COLS_PATH):
        print("[ERROR] Model not found. Please run train.py first.")
        sys.exit(1)
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(COLS_PATH)
    return model, feature_columns


def predict_url(url: str, model=None, feature_columns=None):
    """
    Returns: (label, confidence_percent, features_dict)
    label = "Malicious" or "Benign"
    """
    if model is None or feature_columns is None:
        model, feature_columns = load_model()

    feats = extract_features(url)
    if feats is None:
        return "Invalid URL", 0.0, {}

    # Ensure all columns exist
    for col in feature_columns:
        if col not in feats:
            feats[col] = -1 if "age" in col else 0

    X = pd.DataFrame([feats])[feature_columns]
    X = X.fillna(-1)

    pred = model.predict(X)[0]
    proba = model.predict_proba(X)[0]

    label = "Malicious" if pred == 1 else "Benign"
    confidence = float(max(proba) * 100)

    return label, confidence, feats


def main():
    print("=" * 55)
    print("  Malicious Website Detection - Medium Version")
    print("=" * 55)

    model, feature_columns = load_model()

    while True:
        url = input("\nEnter URL (or 'quit' to exit): ").strip()
        if url.lower() in ("quit", "exit", "q"):
            break
        if not url:
            continue

        label, conf, feats = predict_url(url, model, feature_columns)

        print("-" * 55)
        if label == "Malicious":
            print(f"  ⚠️  Result     : {label}")
        else:
            print(f"  ✅  Result     : {label}")
        print(f"     Confidence : {conf:.2f}%")
        print(f"     Domain Age : {feats.get('domain_age_days', 'N/A')} days")
        print(f"     Suspicious words: {feats.get('suspicious_words', 0)}")
        print(f"     Has IP     : {bool(feats.get('has_ip', 0))}")
        print(f"     Entropy    : {feats.get('entropy', 0)}")
        print("-" * 55)


if __name__ == "__main__":
    main()
