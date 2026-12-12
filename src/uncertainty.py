"""Bootstrap 95% confidence intervals for the test-set metrics."""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import features as F
from .evaluate import bootstrap_ci


def run() -> dict:
    bundle = joblib.load(C.MODELS_DIR / "best_model.joblib")
    df = pd.read_parquet(C.PRODUCT_TABLE)
    test_ids = set(json.loads((C.DATA_PROCESSED / "split.json").read_text())["test"])
    test = df[df["product_id"].isin(test_ids)]
    y = test[F.TARGET].astype(int).values
    p = bundle["pipeline"].predict_proba(test[bundle["features"]])[:, 1]

    out = {
        "model": bundle["model_name"],
        "test_products": int(len(y)),
        "test_successful": int(y.sum()),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "ci95": bootstrap_ci(y, p, bundle["threshold"]),
    }
    (C.METRICS_DIR / "test_uncertainty.json").write_text(json.dumps(out, indent=2))
    ci = out["ci95"]
    print(f"Test ROC-AUC {out['roc_auc']:.3f}, 95% CI {ci['roc_auc'][0]:.3f}-{ci['roc_auc'][1]:.3f}")
    print(f"Test F1 95% CI {ci['f1'][0]:.3f}-{ci['f1'][1]:.3f}; "
          f"MCC 95% CI {ci['mcc'][0]:.3f}-{ci['mcc'][1]:.3f}")
    print(f"Share of resamples with ROC-AUC <= 0.5: {ci['p_roc_auc_at_or_below_chance']:.2%}")
    return out


if __name__ == "__main__":
    run()
