"""Cut-off policy, chosen on validation data only."""
import numpy as np


def top_fraction(p_val, fraction=0.10):
    """Score above which an account is in the highest-scoring `fraction`."""
    return float(np.quantile(p_val, 1 - fraction))


def table(y, p, cutoffs=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for c in cutoffs:
        flag = p >= c
        tp = int((flag & (y == 1)).sum())
        rows.append({"cutoff": c, "flagged": int(flag.sum()),
                     "precision": tp / flag.sum() if flag.any() else None,
                     "recall": tp / max(int((y == 1).sum()), 1)})
    return rows


def recall_top_decile(y, p):
    y = np.asarray(y)
    top = np.argsort(-np.asarray(p), kind="stable")[: max(1, len(y) // 10)]
    return float(y[top].sum() / max(y.sum(), 1))
