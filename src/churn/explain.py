"""Global importance (permutation) and local sensitivity (swap to cohort-typical value)."""
import pandas as pd
from sklearn.inspection import permutation_importance

from .schema import FEATURES, NUMERIC


def cohort_typical(X):
    return {c: float(X[c].median()) if c in NUMERIC else X[c].mode()[0] for c in FEATURES}


def global_importance(model, X, y, seed=42):
    r = permutation_importance(model, X, y, scoring="average_precision", n_repeats=5, random_state=seed)
    return sorted(zip(FEATURES, r.importances_mean.round(4).tolist()), key=lambda t: -t[1])


def local(model, row: pd.DataFrame, typical, top=5):
    """How much each value moves this account's score versus the typical value. Not causal."""
    variants = pd.concat([row.assign(**{c: typical[c]}) for c in FEATURES], ignore_index=True)
    base = model.predict_proba(row)[0, 1]
    delta = base - model.predict_proba(variants)[:, 1]
    out = [{"feature": c, "value": row.iloc[0][c], "typical": typical[c], "effect": float(d)}
           for c, d in zip(FEATURES, delta)]
    return sorted(out, key=lambda r: -abs(r["effect"]))[:top]
