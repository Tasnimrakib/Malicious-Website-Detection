# Malicious Website Detection (Medium Version)

Lexical + Host-based Features + XGBoost Classifier

## Features Used

**Lexical Features:**
- URL / Domain / Path / Query length
- Number of digits, letters, special characters
- Count of `.` `-` `_` `/` `?` `=` `@` `&` `%` `#`
- Number of subdomains
- Has IP address, Has HTTPS, Has WWW, Has Port
- Suspicious keywords count
- Entropy, Digit ratio, Special ratio
- TLD length & Suspicious TLD flag

**Host-based Features:**
- Domain age (days) via WHOIS
- Is short-lived (< 90 days)
- Is very new (< 30 days)

## Project Structure

```
malicious-website-detection/
├── data/
│   └── urls.csv              ← Your dataset (url, label)
├── models/                   ← Trained model will be saved here
├── src/
│   ├── feature_extraction.py
│   ├── train.py
│   └── predict.py
├── app.py                    ← Web interface
├── requirements.txt
└── README.md
```

## Installation

```bash
cd malicious-website-detection
python -m venv venv

# Linux / Mac
source venv/bin/activate

# Windows
venv\Scripts\activate

pip install -r requirements.txt
```

## How to Run

### 1. Train the Model
```bash
python src/train.py
```
- Uses `data/urls.csv  (or pass --data path)`
- Saves model to `models/xgb_model.pkl`

### 2. Command Line Prediction
```bash
python src/predict.py
```

### 3. Web Interface
```bash
python app.py
```
Then open: **http://127.0.0.1:5000**

## Dataset Format

Your CSV must have two columns:

| url                          | label |
|------------------------------|-------|
| https://www.google.com       | 0     |
| https://paypal-secure.tk/... | 1     |

- `0` = Benign
- `1` = Malicious

A small sample dataset is already included so you can test immediately.

## Upgrade Dataset (Recommended)

For better accuracy, download a larger dataset:

- Kaggle: "Malicious URL Classification 706k"
- UCI: PhiUSIIL Phishing URL Dataset
- Combine PhishTank + OpenPhish + Alexa/Tranco top sites

Replace `data/urls.csv  (or pass --data path)` with your larger file and re-train.

## Research Workflow (new)

```bash
# 1. Train + compare Random Forest vs XGBoost (lexical features, large dataset)
python src/train.py --data data/urls_big.csv --max-rows 200000
#    -> models/metrics.json, xgb_model.pkl, rf_model.pkl, shap_summary.png

# 2. Cross-dataset test (a dataset NOT used for training)
python src/evaluate.py --data data/other_dataset.csv

# 3. Evasion / adversarial test
python src/adversarial_test.py
```

- `--whois` adds WHOIS features but is extremely slow: use it only on small samples.
- Per-URL explanations in the web app use XGBoost's built-in TreeSHAP.
- Dataset: put the CSV in `data/` (columns `url` + `label`/`type`/`result`; text labels like
  benign/phishing/malware are converted to 0/1 automatically).

## Deploying on Render

1. Commit `models/xgb_model.pkl` and `models/feature_columns.pkl` (small).
2. Environment variables: `SECRET_KEY` (random string), optional `ENABLE_WHOIS=0` (faster).
3. Start command: `gunicorn app:app`
4. SQLite (`database.db`) is wiped on free-tier restarts.

## Notes

- WHOIS lookup is slow and sometimes fails (rate-limit / privacy). Domain age will show as -1 or "Unknown" in that case. The model still works well with only lexical features.
- For production use, add caching for WHOIS results and consider using paid WHOIS/RDAP APIs.
- This tool is for educational & research purposes. Always combine with other security layers.

## Author

Built as a complete Medium-level project for Malicious Website Detection.
