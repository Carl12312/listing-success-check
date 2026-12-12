"""Seller-history features computed only from sales completed before each listing."""

from __future__ import annotations

import json

import pandas as pd

from . import config as C
from .leakage_check import check_temporal_cutoff

FEATURES = [
    "seller_prior_avg_review",
    "seller_prior_on_time_rate",
    "seller_prior_product_count",
    "seller_is_new",
]


def _delivered_items(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = raw["orders"].copy()
    for col in (
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ):
        orders[col] = pd.to_datetime(orders[col])
    orders = orders[orders["order_status"] == C.ORDER_STATUS_KEPT]

    return raw["order_items"][["order_id", "product_id", "seller_id"]].merge(
        orders[
            [
                "order_id",
                "order_purchase_timestamp",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ]
        ],
        on="order_id",
    )


def _events(raw: dict[str, pd.DataFrame]):
    items = _delivered_items(raw)

    sales = items.drop_duplicates(["order_id", "product_id"])[
        ["seller_id", "product_id", "order_id", "order_purchase_timestamp"]
    ]

    sellers_per_order = items.groupby("order_id")["seller_id"].nunique()
    single = sellers_per_order[sellers_per_order == 1].index
    orders1 = (
        items[items["order_id"].isin(single)]
        .drop_duplicates("order_id")[
            [
                "order_id",
                "seller_id",
                "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ]
        ]
        .dropna(subset=["order_delivered_customer_date"])
    )
    orders1["on_time"] = (
        orders1["order_delivered_customer_date"]
        <= orders1["order_estimated_delivery_date"]
    ).astype(float)

    rv = raw["reviews"].copy()
    rv["review_answer_timestamp"] = pd.to_datetime(rv["review_answer_timestamp"])
    rv = rv.groupby("order_id").agg(
        review_score=("review_score", "mean"),
        review_known_at=("review_answer_timestamp", "max"),
    )
    reviews1 = orders1[["order_id", "seller_id"]].merge(
        rv, left_on="order_id", right_index=True
    )

    return sales, orders1, reviews1


def listing_frame(sales: pd.DataFrame, product_ids) -> pd.DataFrame:
    s = sales[sales["product_id"].isin(product_ids)]

    listed = s.groupby("product_id")["order_purchase_timestamp"].min().rename("listed_at")

    per_seller = (
        s.groupby(["product_id", "seller_id"])
        .agg(units=("order_id", "size"), first_sale=("order_purchase_timestamp", "min"))
        .reset_index()
        .sort_values(["product_id", "units", "first_sale"], ascending=[True, False, True])
    )
    primary = per_seller.drop_duplicates("product_id").set_index("product_id")["seller_id"]
    n_sellers = per_seller.groupby("product_id").size().rename("n_sellers")

    return pd.concat([listed, primary.rename("seller_id"), n_sellers], axis=1).reset_index()


def build(raw: dict[str, pd.DataFrame], product_ids) -> tuple[pd.DataFrame, dict]:
    sales, orders1, reviews1 = _events(raw)
    base = listing_frame(sales, product_ids)

    prior_sales = base.merge(sales, on="seller_id", suffixes=("", "_hist"))
    prior_sales = prior_sales[
        (prior_sales["order_purchase_timestamp"] < prior_sales["listed_at"])
        & (prior_sales["product_id_hist"] != prior_sales["product_id"])
    ]
    check_temporal_cutoff(prior_sales, "listed_at", "order_purchase_timestamp")
    prior_count = prior_sales.groupby("product_id")["product_id_hist"].nunique()

    prior_del = base.merge(orders1, on="seller_id")
    prior_del = prior_del[prior_del["order_delivered_customer_date"] < prior_del["listed_at"]]
    check_temporal_cutoff(prior_del, "listed_at", "order_delivered_customer_date")
    on_time = prior_del.groupby("product_id")["on_time"].mean()

    prior_rev = base.merge(reviews1, on="seller_id")
    prior_rev = prior_rev[prior_rev["review_known_at"] < prior_rev["listed_at"]]
    check_temporal_cutoff(prior_rev, "listed_at", "review_known_at")
    avg_review = prior_rev.groupby("product_id")["review_score"].mean()

    out = base.set_index("product_id")
    out["seller_prior_product_count"] = prior_count.reindex(out.index).fillna(0).astype(int)
    out["seller_prior_on_time_rate"] = on_time.reindex(out.index)
    out["seller_prior_avg_review"] = avg_review.reindex(out.index)
    out["seller_is_new"] = (out["seller_prior_product_count"] == 0).astype(int)
    out = out.reset_index()

    n = len(out)
    coverage = {
        "n_products": n,
        "multi_seller_products": int((out["n_sellers"] > 1).sum()),
        "new_seller_products": int(out["seller_is_new"].sum()),
        "new_seller_pct": round(100 * out["seller_is_new"].mean(), 2),
        "no_prior_review_products": int(out["seller_prior_avg_review"].isna().sum()),
        "no_prior_delivery_products": int(out["seller_prior_on_time_rate"].isna().sum()),
        "listing_date_range": [str(out["listed_at"].min()), str(out["listed_at"].max())],
    }
    (C.METRICS_DIR / "seller_history_coverage.json").write_text(json.dumps(coverage, indent=2))

    keep = ["product_id", "seller_id", "listed_at", "n_sellers"] + FEATURES
    return out[keep], coverage
