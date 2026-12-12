"""Data preparation: join the Olist tables, build one row per product and derive the success label."""

from __future__ import annotations

import json

import pandas as pd

from . import config as C
from . import seller_history


def load_raw() -> dict[str, pd.DataFrame]:
    """Read the nine CSVs."""
    missing = [f for f in C.FILES.values() if not (C.DATA_RAW / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing Olist files in data/raw/:\n  "
            + "\n  ".join(missing)
            + "\n\nDownload from "
            "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce"
        )
    return {k: pd.read_csv(C.DATA_RAW / f) for k, f in C.FILES.items()}


def record_count(raw: dict[str, pd.DataFrame]) -> int:
    """Total rows across all nine files."""
    return int(sum(len(df) for df in raw.values()))


def build_order_items(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    orders = raw["orders"]
    delivered = orders.loc[
        orders["order_status"] == C.ORDER_STATUS_KEPT,
        ["order_id", "order_purchase_timestamp"],
    ]

    items = raw["order_items"].merge(raw["products"], on="product_id", how="left")
    items = items.merge(delivered, on="order_id", how="inner")
    items["order_purchase_timestamp"] = pd.to_datetime(items["order_purchase_timestamp"])

    items = items.merge(
        raw["category_translation"], on="product_category_name", how="left"
    )
    items["product_category_name_english"] = items[
        "product_category_name_english"
    ].fillna(items["product_category_name"])

    reviews = raw["reviews"].groupby("order_id", as_index=False)["review_score"].mean()
    items = items.merge(reviews, on="order_id", how="left")

    items["items_in_order"] = items.groupby("order_id")["order_id"].transform("size")

    items.to_parquet(C.DATA_INTERIM / "order_items_joined.parquet", index=False)
    return items


def aggregate_to_product(items: pd.DataFrame, fixed_window: bool | None = None) -> pd.DataFrame:
    """One row per product."""
    fixed_window = C.FIXED_WINDOW if fixed_window is None else fixed_window
    listed = items.groupby("product_id")["order_purchase_timestamp"].min().rename("listed_at")
    window_end = listed + pd.DateOffset(months=C.OBSERVATION_MONTHS)

    if fixed_window:
        items = items.merge(window_end.rename("window_end"), left_on="product_id", right_index=True)
        items = items[items["order_purchase_timestamp"] < items["window_end"]]

    static_cols = [
        "product_category_name",
        "product_category_name_english",
        "product_name_lenght",
        "product_description_lenght",
        "product_photos_qty",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
    ]

    agg = items.groupby("product_id").agg(
        units_sold=("order_item_id", "count"),
        n_orders=("order_id", "nunique"),
        price=("price", "median"),
        freight_value=("freight_value", "median"),
        **{c: (c, "first") for c in static_cols},
    )

    clean = items[items["items_in_order"] == 1] if C.SINGLE_PRODUCT_ORDERS_ONLY else items
    agg["mean_review_score"] = clean.groupby("product_id")["review_score"].mean()

    agg["listed_at"] = listed.reindex(agg.index)
    agg["fully_observed"] = (window_end.reindex(agg.index) <= pd.Timestamp(C.DATA_END))

    return agg.reset_index()


def derive_label(products: pd.DataFrame, fixed_window: bool | None = None) -> tuple[pd.DataFrame, dict]:
    """Two-condition success label."""
    fixed_window = C.FIXED_WINDOW if fixed_window is None else fixed_window
    if fixed_window:
        products = products[products["fully_observed"]]
    sized = products[products["units_sold"] >= C.MIN_UNITS].copy()
    sized = sized[sized["mean_review_score"].notna()]

    units_threshold = sized["units_sold"].quantile(C.UNITS_QUANTILE)

    sized["is_successful"] = (
        (sized["units_sold"] >= units_threshold)
        & (sized["mean_review_score"] >= C.REVIEW_THRESHOLD)
    ).astype(int)

    n_pos = int(sized["is_successful"].sum())
    n_neg = int(len(sized) - n_pos)
    stats = {
        "n_products": int(len(sized)),
        "units_threshold": float(units_threshold),
        "n_successful": n_pos,
        "n_unsuccessful": n_neg,
        "positive_rate": round(100 * n_pos / len(sized), 2),
        "imbalance_ratio": round(n_neg / n_pos, 2) if n_pos else None,
    }
    return sized, stats


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("product_category_name", "product_category_name_english"):
        df[col] = df[col].fillna(C.UNKNOWN_CATEGORY)
    return df


def describe_winsorisation(values: pd.Series, multiplier: float = C.IQR_MULTIPLIER) -> dict:
    """What IQR-fence winsorisation would do to a column."""
    s = values.dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    fence = q3 + multiplier * (q3 - q1)
    capped = s.clip(upper=fence)
    return {
        "fence": round(float(fence), 2),
        "affected_pct": round(100 * float((s > fence).mean()), 2),
        "max_before": round(float(s.max()), 2),
        "max_after": round(float(capped.max()), 2),
        "mean_before": round(float(s.mean()), 2),
        "mean_after": round(float(capped.mean()), 2),
    }


def run() -> pd.DataFrame:
    raw = load_raw()
    print(f"Loaded 9 files, {record_count(raw):,} records total")

    items = build_order_items(raw)
    print(f"Delivered order-items joined: {len(items):,}")

    products = aggregate_to_product(items)
    print(f"Products aggregated: {len(products):,}")

    labelled, stats = derive_label(products)
    print(
        f"After min-{C.MIN_UNITS}-units filter with attributable review: "
        f"{stats['n_products']:,} products\n"
        f"  units threshold (Q3): {stats['units_threshold']:.0f}\n"
        f"  successful / unsuccessful: {stats['n_successful']:,} / "
        f"{stats['n_unsuccessful']:,}\n"
        f"  positive rate: {stats['positive_rate']}%  "
        f"(imbalance {stats['imbalance_ratio']}:1)"
    )

    final = clean(labelled)

    history, coverage = seller_history.build(raw, final["product_id"])
    check = final[["product_id", "listed_at"]].merge(
        history[["product_id", "listed_at"]], on="product_id", suffixes=("", "_h")
    )
    assert (check["listed_at"] == check["listed_at_h"]).all(), "listing dates disagree"
    final = final.merge(
        history.drop(columns="listed_at"), on="product_id", how="left", validate="one_to_one"
    )
    print(
        f"Seller history attached: {coverage['new_seller_products']:,} products "
        f"({coverage['new_seller_pct']}%) from sellers with no prior sales; "
        f"{coverage['multi_seller_products']:,} sold by more than one seller"
    )

    summary = {"label": stats, "seller_history": coverage, "winsorisation": {}}
    for col in ("price", "freight_value"):
        summary["winsorisation"][f"{col}_order_items"] = describe_winsorisation(items[col])
    for col in C.WINSORISE_COLUMNS:
        summary["winsorisation"][f"{col}_products"] = describe_winsorisation(final[col])
    (C.METRICS_DIR / "preprocessing_summary.json").write_text(json.dumps(summary, indent=2))

    final.to_parquet(C.PRODUCT_TABLE, index=False)
    print(f"\nWrote {C.PRODUCT_TABLE.relative_to(C.ROOT)}  {final.shape}")
    return final


if __name__ == "__main__":
    run()
