"""Dataset-level insights for sellers: what the model relies on across the whole marketplace."""

from __future__ import annotations

import json

import pandas as pd

from . import config as C
from .categories import name as category_name
from .explain import LABELS, REFERENCE_PATH, TREND_MIN_RHO, TREND_WORDS

MIN_CATEGORY_PRODUCTS = 30


def _reference() -> dict:
    return json.loads(REFERENCE_PATH.read_text()) if REFERENCE_PATH.exists() else {}


def factor_importance() -> pd.DataFrame:
    """Share of the model's total SHAP effect per factor, largest first."""
    shares = _reference().get("importance", {})
    rows = [{"key": k, "factor": LABELS[k], "share": float(v)} for k, v in shares.items()]
    return pd.DataFrame(rows, columns=["key", "factor", "share"]).sort_values("share", ascending=False)


def factor_direction(key: str) -> str:
    """Plain-language direction of a factor across the training products."""
    trend = _reference().get("trends", {}).get(key)
    if key == "category":
        return "Some categories succeed more often than others (see below)."
    if key == "package":
        return "Its effect depends on the size of the product, with no single direction."
    if not trend or abs(trend["rho"]) < TREND_MIN_RHO:
        return "No consistent direction: its effect depends on the rest of the listing."
    more, less = TREND_WORDS[key]
    return f"Listings with {more if trend['rho'] > 0 else less} tended to score higher."


def _training_products() -> pd.DataFrame:
    df = pd.read_parquet(C.PRODUCT_TABLE)
    train_ids = set(json.loads((C.DATA_PROCESSED / "split.json").read_text())["train"])
    return df[df["product_id"].isin(train_ids)]


def category_success(min_products: int = MIN_CATEGORY_PRODUCTS) -> tuple[pd.DataFrame, float]:
    """Success rate per category with enough training products, and the overall rate."""
    train = _training_products()
    overall = float(train["is_successful"].mean())
    rates = (train.groupby("product_category_name_english")["is_successful"]
             .agg(rate="mean", products="size").reset_index())
    rates = rates[rates["products"] >= min_products].copy()
    rates["category"] = rates["product_category_name_english"].map(category_name)
    rates["rate"] = 100 * rates["rate"]
    return rates.sort_values("rate", ascending=False), 100 * overall
