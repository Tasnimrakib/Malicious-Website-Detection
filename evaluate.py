"""
Cross-dataset evaluation: test the trained models on a DIFFERENT dataset.

Usage:
    python src/evaluate.py --data data/other_dataset.csv --max-rows 50000

Needs models/xgb_model.pkl, models/rf_model.pkl and feature_columns.pkl (run train.py first).
Result is saved to models/cross_dataset_results.json (use it in the paper).
"""

import os
import sys
import json
import argparse
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_dataset, build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV of a dataset NOT used for training")
    parser.add_argument("--max-rows", type=int, default=50000)
    args = parser.parse_args()

    columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    models = {"XGBoost": joblib.load(os.path.join(MODEL_DIR, "xgb_model.pkl"))}
    rf_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    if os.path.exists(rf_path):
        models["RandomForest"] = joblib.load(rf_path)

    df = load_dataset(args.data, max_rows=args.max_rows or None)
    X, y, _ = build_features(df["url"], df["label"], use_whois=False, desc="Features")
    X = X.reindex(columns=columns, fill_value=-1).fillna(-1)

    results = []
    for name, model in models.items():
        pred = model.predict(X)
        proba = model.predict_proba(X)[:, 1]
        results.append({
            "model": name,
            "accuracy": round(accuracy_score(y, pred), 4),
            "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "f1": round(f1_score(y, pred, zero_division=0), 4),
            "roc_auc": round(roc_auc_score(y, proba), 4),
        })

    table = pd.DataFrame(results)
    print("\nCROSS-DATASET RESULTS (" + os.path.basename(args.data) + ")")
    print(table.to_string(index=False))

    with open(os.path.join(MODEL_DIR, "cross_dataset_results.json"), "w") as f:
        json.dump({"dataset": os.path.basename(args.data), "rows": len(X), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
