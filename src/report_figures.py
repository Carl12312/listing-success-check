"""Data figures for the report that are not produced by training."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config as C
from . import data_prep as D


def label_censoring() -> pd.DataFrame:
    raw = D.load_raw()
    items = D.build_order_items(raw)
    end = pd.Timestamp(C.DATA_END)

    rows, aucs = [], {}
    for fixed, name in ((False, "Units over the whole dataset period (IR)"),
                        (True, f"Units in the first {C.OBSERVATION_MONTHS} months (fixed window)")):
        lab, stats = D.derive_label(D.aggregate_to_product(items, fixed), fixed)
        age_days = (end - lab["listed_at"]).dt.days
        aucs[name] = roc_auc_score(lab["is_successful"], age_days)
        by_q = lab.groupby(lab["listed_at"].dt.to_period("Q"))["is_successful"].agg(["mean", "size"])
        for q, r in by_q.iterrows():
            rows.append({"label": name, "quarter": str(q), "success_rate": r["mean"],
                         "products": int(r["size"]), "n_total": stats["n_products"]})

    table = pd.DataFrame(rows)
    table.to_csv(C.METRICS_DIR / "label_censoring.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for name, grp in table.groupby("label", sort=False):
        grp = grp[grp["products"] >= 50]
        ax.plot(grp["quarter"], 100 * grp["success_rate"], marker="o",
                label=f"{name}\nlisting date alone: ROC-AUC {aucs[name]:.3f}")
    ax.set_ylabel("Products labelled successful (%)")
    ax.set_xlabel("Quarter the product was first sold")
    ax.set_ylim(0, 30)
    ax.set_title("Counting sales over the whole period penalises late listings;\n"
                 "a fixed observation window removes most of the trend", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_label_censoring.png", dpi=200)
    plt.close(fig)

    for name, auc in aucs.items():
        print(f"{name}: listing-date ROC-AUC {auc:.3f}")
    return table


if __name__ == "__main__":
    label_censoring()
    print("Saved reports/figures/fig_label_censoring.png and reports/metrics/label_censoring.csv")
