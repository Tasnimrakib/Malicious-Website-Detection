"""
Train and compare Random Forest and XGBoost for Malicious Website Detection.

Usage:
    python src/train.py                       # data/urls.csv, lexical features only
    python src/train.py --data data/big.csv --max-rows 200000
    python src/train.py --whois               # include WHOIS (only for small datasets!)

Outputs (models/):
    xgb_model.pkl, feature_columns.pkl   -> used by the web app
    rf_model.pkl                         -> comparison only (large, do not commit)
    metrics.json                         -> model comparison table (for the paper)
    test_set.csv                         -> held-out URLs (used by adversarial_test.py)
    shap_summary.png                     -> SHAP plot (only if `shap` is installed)
"""

import os
import sys
import json
import time
import argparse
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from data_utils import load_dataset, build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def evaluate(name, model, X_test, y_test, train_seconds):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    metrics = {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred), 4),
        "recall": round(recall_score(y_test, y_pred), 4),
        "f1": round(f1_score(y_test, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "train_seconds": round(train_seconds, 1),
    }
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred, target_names=["Benign", "Malicious"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.join(BASE_DIR, "data", "urls.csv"))
    parser.add_argument("--max-rows", type=int, default=200000,
                        help="Sample at most N rows (keeps training fast). 0 = use all.")
    parser.add_argument("--whois", action="store_true",
                        help="Add WHOIS domain-age features (very slow; small datasets only).")
    args = parser.parse_args()

    if not os.path.exists(args.data):
        fallback = os.path.join(BASE_DIR, "data", "urls_sample.csv")
        print(f"{args.data} not found -> using {fallback}")
        args.data = fallback

    df = load_dataset(args.data, max_rows=args.max_rows or None)
    X, y, urls = build_features(df["url"], df["label"], use_whois=args.whois)

    if len(X) < 50:
        print("[ERROR] Too few samples after feature extraction.")
        sys.exit(1)
    X = X.fillna(-1)

    X_train, X_test, y_train, y_test, _, urls_test = train_test_split(
        X, y, urls, test_size=0.2, random_state=42, stratify=y
    )

    # ---------- XGBoost ----------
    t0 = time.time()
    xgb = XGBClassifier(
        n_estimators=250, max_depth=8, learning_rate=0.08, subsample=0.85,
        colsample_bytree=0.85, min_child_weight=2, gamma=0.1, reg_alpha=0.1,
        reg_lambda=1.0, random_state=42, eval_metric="logloss", n_jobs=-1,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    xgb_metrics = evaluate("XGBoost", xgb, X_test, y_test, time.time() - t0)

    # ---------- Random Forest ----------
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=25, min_samples_leaf=2,
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_metrics = evaluate("RandomForest", rf, X_test, y_test, time.time() - t0)

    # ---------- Comparison ----------
    comparison = pd.DataFrame([xgb_metrics, rf_metrics])
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(comparison.to_string(index=False))

    # ---------- Feature importance ----------
    importance = pd.DataFrame({
        "feature": X.columns, "xgboost": xgb.feature_importances_,
        "random_forest": rf.feature_importances_,
    }).sort_values("xgboost", ascending=False)
    print("\nTop 15 features:")
    print(importance.head(15).to_string(index=False))

    # ---------- Save ----------
    joblib.dump(xgb, os.path.join(MODEL_DIR, "xgb_model.pkl"), compress=3)
    joblib.dump(list(X.columns), os.path.join(MODEL_DIR, "feature_columns.pkl"))
    joblib.dump(rf, os.path.join(MODEL_DIR, "rf_model.pkl"), compress=3)

    with open(os.path.join(MODEL_DIR, "metrics.json"), "w") as f:
        json.dump({"dataset": os.path.basename(args.data), "rows_used": len(X),
                   "whois_features": args.whois,
                   "results": [xgb_metrics, rf_metrics]}, f, indent=2)

    # Held-out URLs (max 20k) for adversarial_test.py
    test_df = pd.DataFrame({"url": urls_test, "label": y_test})
    if len(test_df) > 20000:
        test_df = test_df.sample(n=20000, random_state=42)
    test_df.to_csv(os.path.join(MODEL_DIR, "test_set.csv"), index=False)

    # ---------- SHAP plot (optional) ----------
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sample = X_test.sample(n=min(2000, len(X_test)), random_state=42)
        shap_values = shap.TreeExplainer(xgb).shap_values(sample)
        shap.summary_plot(shap_values, sample, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(MODEL_DIR, "shap_summary.png"), dpi=150)
        plt.close()
        print("SHAP summary plot saved -> models/shap_summary.png")
    except ImportError:
        print("(Skipped SHAP plot: run `pip install shap matplotlib` to create it)")

    print("\nSaved models/xgb_model.pkl, feature_columns.pkl, rf_model.pkl, metrics.json")
    print("Training finished successfully!")


if __name__ == "__main__":
    main()
