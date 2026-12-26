# Customer Churn Prediction

**Live page:** https://mrbkiran.github.io/customer-churn-prediction/

Estimate which accounts in a historical telecom sample resemble churned customers, with a single-account form, a batch report and a review flag for scores near the cut-off.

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

## How it works

`CSV or table -> src/churn/ (validate, features, model, evaluate) -> app/streamlit_app.py`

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
