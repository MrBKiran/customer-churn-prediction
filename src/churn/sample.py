"""Original synthetic accounts for tests and the demo. Not real customers."""
import numpy as np
import pandas as pd

from .schema import CATEGORICAL


def make(n=400, seed=0):
    rng = np.random.default_rng(seed)
    yn = ["Yes", "No"]
    d = {c: rng.choice(yn, n) for c in CATEGORICAL}
    d["gender"] = rng.choice(["Female", "Male"], n)
    d["InternetService"] = rng.choice(["DSL", "Fiber optic", "No"], n)
    d["Contract"] = rng.choice(["Month-to-month", "Two year"], n)
    d["PaymentMethod"] = rng.choice(["Mailed check", "Electronic check"], n)
    df = pd.DataFrame(d)
    df["customerID"] = [f"FAKE-{i:05d}" for i in range(n)]
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 72, n)
    df["MonthlyCharges"] = rng.uniform(20, 110, n).round(2)
    df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "
    p = 0.1 + 0.5 * (df["Contract"] == "Month-to-month") - 0.001 * df["tenure"]
    df["Churn"] = np.where(rng.random(n) < p, "Yes", "No")
    return df
