"""Export the logistic model for the web page in docs/ (it scores about the same as CatBoost)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import explain, threshold
from .schema import CATEGORICAL, NUMERIC, clean
from .train import logistic, metrics, split


def site_data(df):
    X, y, _, _ = clean(df)
    (X_tr, y_tr), (X_va, _), (X_te, y_te) = split(X, y)
    model = logistic().fit(X_tr, y_tr)
    pre, clf = model.named_steps["pre"], model.named_steps["clf"]
    num, onehot = pre.named_transformers_["num"], pre.named_transformers_["cat"]
    coefs = clf.coef_[0].tolist()
    numeric = [{"name": n, "median": float(num[0].statistics_[i]), "mean": float(num[1].mean_[i]),
                "scale": float(num[1].scale_[i]), "coef": coefs[i]} for i, n in enumerate(NUMERIC)]
    categorical, at = [], len(NUMERIC)
    for name, values in zip(CATEGORICAL, onehot.categories_):
        categorical.append({"name": name, "values": list(values), "coefs": coefs[at:at + len(values)]})
        at += len(values)
    p_te = model.predict_proba(X_te)[:, 1]
    bins = np.clip((p_te * 20).astype(int), 0, 19)
    return {
        "intercept": float(clf.intercept_[0]), "numeric": numeric, "categorical": categorical,
        "typical": explain.cohort_typical(X_tr),
        "cutoff": threshold.top_fraction(model.predict_proba(X_va)[:, 1]),
        "histogram": [{"total": int((bins == b).sum()), "churned": int(y_te.to_numpy()[bins == b].sum())}
                      for b in range(20)],
        "test": {"accounts": len(y_te), **metrics(y_te, p_te)},
    }


if __name__ == "__main__":
    data = site_data(pd.read_csv("data/raw/telco.csv"))
    Path("docs/data.json").write_text(json.dumps(data, separators=(",", ":")))
    print("wrote docs/data.json", data["test"])
