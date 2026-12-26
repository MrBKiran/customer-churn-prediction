"""Score accounts with a saved bundle and flag data-quality and review cases."""
from .schema import clean


def score(bundle, df, margin=0.10):
    X, _, _, rejected = clean(df.drop(columns=["Churn"], errors="ignore"))
    out = X[[]].copy()
    out["row"] = [df.index.get_loc(i) for i in X.index]  # row numbers, never customer IDs
    if len(X):
        out["risk"] = bundle["model"].predict_proba(X)[:, 1]
        out["contact"] = out["risk"] >= bundle["cutoff"]
        out["review"] = (out["risk"] - bundle["cutoff"]).abs() <= margin
        warn = []
        for _, r in X.iterrows():
            w = [f"unseen {c}: {r[c]}" for c, known in bundle["categories"].items() if r[c] not in known]
            if r[["TotalCharges"]].isna().any():
                w.append("TotalCharges missing")
            warn.append("; ".join(w))
        out["warning"] = warn
    return out.reset_index(drop=True), rejected
