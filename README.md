# Customer Churn Prediction

**Live page:** https://mrbkiran.github.io/customer-churn-prediction/

## What it does

A telecom company wants to know which accounts to contact before they leave. Given an account's contract, services, tenure and charges, this project gives a churn risk score, marks the top-scoring accounts for a contact list, and flags scores near the cut-off for a person to review. You can score one account or upload a CSV of many.

It learns from one snapshot of past customers, so a score means "looks like the customers who left", not "will leave by a certain date".

## Architecture

```mermaid
flowchart TD
    csv[("Telco CSV")] --> schema["schema.py<br/>check rows"]
    schema --> train["train.py<br/>logistic and CatBoost,<br/>70/15/15 split"]
    train --> model[("artifacts/model.joblib")]
    model --> predict["predict.py<br/>score and flag"]
    predict --> app["Streamlit app"]
    model --> app
    schema --> export["export.py<br/>fit logistic"]
    export --> json[("docs/data.json")]
    json --> page["Web page<br/>model.js scores in the browser"]
```

| File | What it does |
|---|---|
| `src/churn/schema.py` | Required columns, type conversion, and rejecting bad rows with a reason |
| `src/churn/train.py` | Trains both models, picks one on validation, reports once on test |
| `src/churn/threshold.py` | Sets the contact cut-off at the top 10% of validation scores |
| `src/churn/explain.py` | Permutation importance, and how one account differs from a typical one |
| `src/churn/predict.py` | Scores accounts and warns about unseen or missing values |
| `src/churn/export.py` | Writes the logistic model's numbers for the web page |
| `app/streamlit_app.py` | Single-account form and batch report |
| `docs/` | The web page: the same logistic formula in JavaScript |

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m churn.train
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Tests run offline on generated examples and need no account.

## Data

Download [Telco-Customer-Churn.csv](https://raw.githubusercontent.com/IBM-Labs/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (IBM Labs) to `data/raw/telco.csv`. Check its terms before redistributing; it is not committed here.

## Results

Test split: 1057 accounts (train 4930, validation 1056), seed 42.

| model | ROC-AUC | average precision | Brier | recall in top decile |
|---|---|---|---|---|
| logistic | 0.845 | 0.658 | 0.136 | 28.8% |
| catboost | 0.842 | 0.665 | 0.136 | 28.5% |

`catboost` was picked on validation average precision. The two are practically tied on test, so the
logistic baseline is a reasonable choice if you want the simpler model. p95 latency for one row:
1.2 ms (CPU, Python 3.11.9).

Full run record: `reports/metrics.json`.

## Limitations

Snapshot classification only: there is no timeline, so no forecast horizon. Local signals show model sensitivity, not what would retain a customer. Global importance uses permutation importance instead of SHAP.

## Web page

`docs/` is a static page. It runs the logistic regression model in the browser. Uploaded CSV files never leave the browser.

```
python -m http.server -d docs
```

Then open http://localhost:8000. To refresh the page's data, install `requirements-dev.txt` and run `python -m churn.export` with `PYTHONPATH=src`. `tests/test_site.py` checks the page against the Python code and needs Node.
