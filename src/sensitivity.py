"""Sensitivity of the label and model to the observation window length."""

from __future__ import annotations

import warnings

import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config as C
from . import data_prep as D

warnings.filterwarnings("ignore")

WINDOWS = [3, 6, 9, 12]


def run() -> pd.DataFrame:
    import joblib

    bundle = joblib.load(C.MODELS_DIR / "best_model.joblib")
    spec = bundle["pipeline"]
    cols = bundle["features"]

    raw = D.load_raw()
    items = D.build_order_items(raw)
    end = pd.Timestamp(C.DATA_END)
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_SEED)

    rows, original = [], C.OBSERVATION_MONTHS
    try:
        for months in WINDOWS:
            C.OBSERVATION_MONTHS = months
            lab, stats = D.derive_label(D.aggregate_to_product(items, True), True)
            lab = D.clean(lab)
            age = (end - lab["listed_at"]).dt.days
            X, y = lab[cols], lab["is_successful"].astype(int)
            auc = cross_val_score(clone(spec), X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
            rows.append({
                "window_months": months,
                "listed_before": str((end - pd.DateOffset(months=months)).date()),
                "products": stats["n_products"],
                "units_threshold": stats["units_threshold"],
                "positive_rate_pct": stats["positive_rate"],
                "listing_date_auc": round(roc_auc_score(y, age), 3),
                "cv_roc_auc": round(float(auc.mean()), 3),
                "cv_roc_auc_sd": round(float(auc.std()), 3),
            })
            print(rows[-1])
    finally:
        C.OBSERVATION_MONTHS = original

    table = pd.DataFrame(rows)
    table.to_csv(C.METRICS_DIR / "window_sensitivity.csv", index=False)
    print("\n" + table.to_string(index=False))
    return table


if __name__ == "__main__":
    run()
    print("\nSaved reports/metrics/window_sensitivity.csv")
