"""Recompute the dataset figures reported in the IR and compare them."""

from __future__ import annotations

import pandas as pd

from . import config as C
from . import data_prep as D

TYPO = "IR figure looks like a typo"
LABEL = "IR label used the whole period, not a fixed window"
CAPPING = "IR capped order items, not products"

IR_FIGURES = {
    "total_records": (1_550_922, 0, None),
    "n_products_file": (32_951, 0, None),
    "products_missing_category": (610, 0, None),
    "missing_category_pct": (1.85, 0.01, None),
    "n_orders": (99_441, 0, None),
    "n_delivered": (96_478, 0, None),
    "delivered_pct": (97.02, 0.01, None),
    "n_reviews": (99_224, 0, None),
    "mean_review_score": (4.09, 0.01, None),
    "reviews_4_or_5_pct": (77.07, 0.01, None),
    "price_median_items": (74.90, 0.01, TYPO),
    "price_mean_items": (120.65, 0.01, None),
    "price_max_items": (6735.00, 0.01, None),
    "description_length_median": (595, 0, None),
    "description_length_max": (1200, 0, TYPO),
    "photos_qty_median": (1, 0, None),
    "photos_qty_max": (2000, 0, TYPO),
    "top10_category_pct": (64.17, 0.01, None),
    "n_categories": (71, 0, None),
    "delivered_order_items": (110_197, 0, None),
    "products_with_delivered_sales": (32_216, 0, None),
    "ir_label_n_products": (4_715, 0, LABEL),
    "ir_label_units_threshold": (13, 0, LABEL),
    "ir_label_n_successful": (933, 0, LABEL),
    "ir_label_n_unsuccessful": (3_782, 0, LABEL),
    "ir_label_positive_rate": (19.79, 0.01, LABEL),
    "price_affected_pct_items": (7.48, 0.01, CAPPING),
    "price_max_after_items": (277.40, 0.01, CAPPING),
    "price_mean_after_items": (98.44, 0.01, CAPPING),
    "freight_affected_pct_items": (10.77, 0.01, CAPPING),
    "freight_max_before_items": (409.68, 0.01, None),
    "freight_max_after_items": (33.25, 0.01, None),
    "freight_mean_before_items": (124.88, 0.01, TYPO),
    "freight_mean_after_items": (98.44, 0.01, TYPO),
}

SUSPECT = {TYPO}


def collect() -> tuple[dict, dict]:
    raw = D.load_raw()
    out: dict[str, float] = {"total_records": D.record_count(raw)}

    p = raw["products"]
    out["n_products_file"] = len(p)
    missing = int(p["product_category_name"].isna().sum())
    out["products_missing_category"] = missing
    out["missing_category_pct"] = round(100 * missing / len(p), 2)
    out["description_length_median"] = float(p["product_description_lenght"].median())
    out["description_length_max"] = float(p["product_description_lenght"].max())
    out["photos_qty_median"] = float(p["product_photos_qty"].median())
    out["photos_qty_max"] = float(p["product_photos_qty"].max())
    english = p.merge(raw["category_translation"], on="product_category_name", how="left")[
        "product_category_name_english"
    ].dropna()
    counts = english.value_counts()
    out["n_categories"] = int(counts.size)
    out["top10_category_pct"] = round(100 * counts.head(10).sum() / len(english), 2)

    o = raw["orders"]
    out["n_orders"] = len(o)
    delivered = int((o["order_status"] == C.ORDER_STATUS_KEPT).sum())
    out["n_delivered"] = delivered
    out["delivered_pct"] = round(100 * delivered / len(o), 2)

    r = raw["reviews"]
    out["n_reviews"] = len(r)
    out["mean_review_score"] = round(float(r["review_score"].mean()), 2)
    out["reviews_4_or_5_pct"] = round(100 * float((r["review_score"] >= 4).mean()), 2)

    it = raw["order_items"]
    out["price_median_items"] = float(it["price"].median())
    out["price_mean_items"] = round(float(it["price"].mean()), 2)
    out["price_max_items"] = float(it["price"].max())

    items = D.build_order_items(raw)
    out["delivered_order_items"] = len(items)
    out["products_with_delivered_sales"] = int(items["product_id"].nunique())

    for col, short in (("price", "price"), ("freight_value", "freight")):
        w = D.describe_winsorisation(items[col])
        out[f"{short}_affected_pct_items"] = w["affected_pct"]
        out[f"{short}_max_before_items"] = w["max_before"]
        out[f"{short}_max_after_items"] = w["max_after"]
        out[f"{short}_mean_before_items"] = w["mean_before"]
        out[f"{short}_mean_after_items"] = w["mean_after"]

    _, ir = D.derive_label(D.aggregate_to_product(items, False), False)
    out["ir_label_n_products"] = ir["n_products"]
    out["ir_label_units_threshold"] = ir["units_threshold"]
    out["ir_label_n_successful"] = ir["n_successful"]
    out["ir_label_n_unsuccessful"] = ir["n_unsuccessful"]
    out["ir_label_positive_rate"] = ir["positive_rate"]

    _, now = D.derive_label(D.aggregate_to_product(items, True), True)
    return out, now


def report(actual: dict) -> pd.DataFrame:
    rows = []
    for key, (expected, tol, note) in IR_FIGURES.items():
        got = actual.get(key)
        ok = got is not None and abs(float(got) - float(expected)) <= tol
        status = "match" if ok else ("suspect" if note in SUSPECT else "differs")
        rows.append({"quantity": key, "IR": expected, "recomputed": got,
                     "status": status, "note": "" if ok else (note or "")})
    return pd.DataFrame(rows)


def main() -> None:
    actual, now = collect()
    df = report(actual)
    pd.set_option("display.width", 140)
    print(df.to_string(index=False))

    out_path = C.METRICS_DIR / "ir_verification.csv"
    df.to_csv(out_path, index=False)

    counts = df["status"].value_counts().to_dict()
    print(f"\n{counts.get('match', 0)} match | {counts.get('differs', 0)} differ | "
          f"{counts.get('suspect', 0)} suspect")
    print(f"\nLabel in use (fixed {C.OBSERVATION_MONTHS}-month window): "
          f"{now['n_products']:,} products | Q3 {now['units_threshold']:.0f} units | "
          f"{now['n_successful']:,} / {now['n_unsuccessful']:,} | "
          f"{now['positive_rate']}% | {now['imbalance_ratio']}:1")
    print(f"Written to {out_path.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
