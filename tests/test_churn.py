import joblib
import numpy as np
import pytest

from churn import sample, train
from churn.predict import score
from churn.schema import FEATURES, clean


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("art")
    bundle, report = train.run(sample.make(600), artifacts=d)
    return bundle, report, d


def test_no_target_or_id_in_features(trained):
    assert not {"Churn", "customerID"} & set(trained[0]["features"])


def test_identical_rows_and_unseen_contract(trained):
    df = sample.make(3).drop(columns="Churn")
    df.iloc[1] = df.iloc[0]
    df.loc[1, "customerID"] = "OTHER"
    df.loc[2, "Contract"], df.loc[2, "TotalCharges"] = "Weekly", " "
    out, rejected = score(trained[0], df)
    assert not rejected and out.risk[0] == out.risk[1]
    assert "unseen Contract" in out.warning[2] and "TotalCharges missing" in out.warning[2]


def test_reload_reorder_and_single_vs_batch(trained):
    bundle, _, d = trained
    df = sample.make(20, seed=3)
    again = joblib.load(d / "model.joblib")
    a = score(bundle, df)[0].risk
    b = score(again, df[df.columns[::-1]])[0].risk
    c = [score(again, df.iloc[[i]])[0].risk[0] for i in range(len(df))]
    assert np.allclose(a, b) and np.allclose(a, c)


def test_bad_input():
    df = sample.make(5)
    with pytest.raises(ValueError, match="Missing required columns"):
        clean(df.drop(columns="tenure"))
    df.loc[0, "tenure"] = -1
    df.loc[1, "Churn"] = "Maybe"
    df.loc[3, "customerID"] = df.loc[2, "customerID"]
    X, _, _, rejected = clean(df)
    assert [r["row"] for r in rejected] == [0, 1, 3] and list(X.columns) == FEATURES
