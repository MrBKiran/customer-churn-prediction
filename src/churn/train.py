"""Train logistic baseline and shallow CatBoost, pick on validation, report once on test."""
import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import explain, threshold
from .schema import CATEGORICAL, FEATURES, NUMERIC, clean

SEED = 42


def logistic():
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def catboost():
    return CatBoostClassifier(depth=4, iterations=300, learning_rate=0.05, cat_features=CATEGORICAL,
                              random_seed=SEED, verbose=False, allow_writing_files=False)


def split(X, y):
    X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_va, X_te, y_va, y_te = train_test_split(X_rest, y_rest, test_size=0.50, stratify=y_rest,
                                              random_state=SEED)
    return (X_tr, y_tr), (X_va, y_va), (X_te, y_te)


def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "average_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "recall_top_decile": threshold.recall_top_decile(y, p)}


def run(df, artifacts=None, report=None):
    X, y, _, rejected = clean(df)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = split(X, y)
    models = {"logistic": logistic().fit(X_tr, y_tr), "catboost": catboost().fit(X_tr, y_tr)}
    val = {k: metrics(y_va, m.predict_proba(X_va)[:, 1]) for k, m in models.items()}
    chosen = max(val, key=lambda k: val[k]["average_precision"])
    model = models[chosen]
    p_va, p_te = model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1]
    cut = threshold.top_fraction(p_va)
    bands = pd.cut(X_te["tenure"], [-1, 12, 24, 48, np.inf], labels=["0-12", "13-24", "25-48", "49+"])
    by_tenure = {str(b): {"support": int((bands == b).sum()), "churned": int(y_te[bands == b].sum()),
                          "roc_auc": roc_auc_score(y_te[bands == b], p_te[bands == b])
                          if y_te[bands == b].nunique() == 2 else None}
                 for b in bands.cat.categories}
    one = X_te.head(1)
    times = []
    for _ in range(100):
        t = time.perf_counter()
        model.predict_proba(one)
        times.append((time.perf_counter() - t) * 1000)
    out = {
        "rows": {"train": len(X_tr), "validation": len(X_va), "test": len(X_te), "rejected": len(rejected)},
        "seed": SEED, "chosen": chosen, "validation": val,
        "test": {k: metrics(y_te, m.predict_proba(X_te)[:, 1]) for k, m in models.items()},
        "test_by_tenure": by_tenure, "top_decile_cutoff": cut,
        "validation_cutoffs": threshold.table(y_va, p_va),
        "global_importance": explain.global_importance(model, X_va, y_va)[:8],
        "latency_ms_p95_single_row": float(np.percentile(times, 95)),
        "device": f"CPU, Python {platform.python_version()}",
    }
    bundle = {"model": model, "features": FEATURES, "cutoff": cut, "typical": explain.cohort_typical(X_tr),
              "categories": {c: sorted(X_tr[c].unique()) for c in CATEGORICAL}}
    if artifacts:
        Path(artifacts).mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, Path(artifacts) / "model.joblib")
        (Path(artifacts) / "rejected.json").write_text(json.dumps(rejected))
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(out, indent=2))
    return bundle, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/telco.csv")
    a = ap.parse_args()
    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} not found. Download it first (see README, 'Data').")
    _, result = run(pd.read_csv(a.data), "artifacts", "reports/metrics.json")
    print(json.dumps(result["test"], indent=2), "\nchosen:", result["chosen"])
