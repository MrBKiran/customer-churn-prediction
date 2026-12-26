"""Column contract and row validation."""
import pandas as pd

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORICAL


def clean(df: pd.DataFrame):
    """Return (features, target or None, ids, rejected) keeping the input row order."""
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. See README for the schema.")
    X = df[FEATURES].copy()
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    for c in CATEGORICAL:
        X[c] = X[c].fillna("Unknown").astype(str).str.strip()
    ids = df["customerID"] if "customerID" in df else pd.Series(df.index, index=df.index)

    reason = pd.Series("", index=df.index, dtype=object)
    reason[(X[["tenure", "MonthlyCharges", "TotalCharges"]] < 0).any(axis=1)] = "negative value"
    reason[X["tenure"].isna() | X["MonthlyCharges"].isna()] = "tenure or MonthlyCharges not a number"
    y = None
    if "Churn" in df:
        y = df["Churn"].map({"Yes": 1, "No": 0})
        reason[y.isna()] = "Churn must be Yes or No"
        if "customerID" in df:
            reason[df["customerID"].duplicated()] = "duplicate customer record"
    keep = reason == ""
    rejected = [{"row": int(i), "reason": r} for i, r in enumerate(reason) if r]
    return X[keep], None if y is None else y[keep].astype(int), ids[keep], rejected
