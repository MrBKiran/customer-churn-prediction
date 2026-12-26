"""The web page in docs/ must give the same answers as the Python code. Needs Node; skipped without it."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from churn import sample
from churn.export import site_data
from churn.schema import clean
from churn.train import logistic, split

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")


def js(expression, data):
    code = ("const M=require('./docs/model.js');const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            f"console.log(JSON.stringify({expression}))")
    out = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True,
                         check=True, cwd=ROOT)
    return json.loads(out.stdout)


def test_browser_scores_match_python():
    df = sample.make(600)
    X, y, _, _ = clean(df)
    (X_tr, y_tr), _, (X_te, _) = split(X, y)
    model = logistic().fit(X_tr, y_tr)
    rows = json.loads(X_te.to_json(orient="records"))
    got = js("d.rows.map(r => M.score(d.m, r))", {"m": site_data(df), "rows": rows})
    assert got == pytest.approx(model.predict_proba(X_te)[:, 1].tolist(), abs=1e-9)


def test_browser_batch_rejects_bad_rows_and_warns():
    df = sample.make(600)
    rows = json.loads(df.head(3).astype(str).to_json(orient="records"))
    rows[0]["tenure"] = "-1"
    rows[1]["Contract"], rows[1]["TotalCharges"] = "Weekly", ""
    out = js("M.batch(d.m, d.rows)", {"m": site_data(df), "rows": rows})
    assert [r["row"] for r in out["rejected"]] == [0]
    assert "unseen Contract" in out["scored"][0]["warning"] and "TotalCharges missing" in out["scored"][0]["warning"]
