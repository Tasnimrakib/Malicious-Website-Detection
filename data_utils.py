"""
Shared helpers: load a URL dataset (binary or multi-class) and build features.
"""

import os
import sys
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from feature_extraction import extract_features

URL_COLUMNS = ["url", "urls", "link"]
LABEL_COLUMNS = ["label", "type", "result", "class", "status"]
BENIGN_NAMES = {"benign", "legitimate", "legit", "good", "safe", "normal", "0"}


def _to_binary(value) -> int:
    """benign/legitimate/0 -> 0, everything else (phishing, malware, ...) -> 1."""
    return 0 if str(value).strip().lower() in BENIGN_NAMES else 1


def load_dataset(path: str, max_rows: int | None = None, seed: int = 42) -> pd.DataFrame:
    """
    Returns a DataFrame with columns: url, label (0 = benign, 1 = malicious),
    plus 'category' (original class name) when the dataset has text labels.
    Column names are detected automatically (url/label/type/result/class).
    """
    if not os.path.exists(path):
        print(f"[ERROR] Dataset not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    url_col = next((c for c in URL_COLUMNS if c in df.columns), None)
    label_col = next((c for c in LABEL_COLUMNS if c in df.columns), None)
    if url_col is None or label_col is None:
        print(f"[ERROR] Could not find url/label columns. Found: {list(df.columns)}")
        sys.exit(1)

    out = pd.DataFrame({"url": df[url_col], "category": df[label_col]})
    out = out.dropna(subset=["url", "category"])
    out["url"] = out["url"].astype(str).str.strip()
    out["label"] = out["category"].map(_to_binary).astype(int)
    out = out.drop_duplicates(subset=["url"])

    if max_rows and len(out) > max_rows:
        out = out.sample(n=max_rows, random_state=seed)

    out = out.reset_index(drop=True)
    print(f"Loaded {len(out)} unique URLs from {os.path.basename(path)}")
    print(f"  Benign   : {(out['label'] == 0).sum()}")
    print(f"  Malicious: {(out['label'] == 1).sum()}")
    return out


def build_features(urls, labels, use_whois: bool = False, desc: str = "Features"):
    """Extract features for each URL. Returns (features_df, labels list, kept_urls list)."""
    rows, kept_labels, kept_urls = [], [], []
    failed = 0
    for url, label in tqdm(list(zip(urls, labels)), desc=desc):
        feats = extract_features(url, use_whois=use_whois)
        if feats is None:
            failed += 1
            continue
        rows.append(feats)
        kept_labels.append(int(label))
        kept_urls.append(url)
    print(f"Extracted: {len(rows)} | Failed: {failed}")
    return pd.DataFrame(rows), kept_labels, kept_urls
