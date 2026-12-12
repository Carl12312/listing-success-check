"""Prediction-time validity enforcement."""

from __future__ import annotations

LABEL_COMPONENTS = {
    "units_sold",
    "n_orders",
    "mean_review_score",
    "is_successful",
}

POST_SALE = {
    "review_score",
    "review_comment_title",
    "review_comment_message",
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "order_approved_at",
    "order_purchase_timestamp",
    "order_status",
    "payment_value",
    "payment_installments",
    "shipping_limit_date",
    "actual_delivery_days",
    "total_revenue",
}

SUSPECT_TOKENS = ("review", "sold", "revenue", "delivered", "payment", "order_")


class LeakageError(AssertionError):
    """Raised when a feature set violates prediction-time validity."""


def check_feature_set(features: list[str], *, allow: set[str] | None = None) -> None:
    """Reject any feature that is part of the label or known only after sale."""
    allow = allow or set()
    features = [f for f in features if f not in allow]

    banned = sorted(set(features) & (LABEL_COMPONENTS | POST_SALE))
    if banned:
        raise LeakageError(
            "Features derived from the label or from post-sale activity: "
            + ", ".join(banned)
        )

    suspect = sorted(
        f for f in features if any(tok in f.lower() for tok in SUSPECT_TOKENS)
    )
    if suspect:
        raise LeakageError(
            "Features whose names suggest post-sale information: "
            + ", ".join(suspect)
            + "\nIf these are temporally cut off seller-history features, pass "
            "them in allow={...} so the exemption is explicit."
        )


def check_temporal_cutoff(df, product_date_col: str, history_date_col: str) -> None:
    violations = (df[history_date_col] >= df[product_date_col]).sum()
    if violations:
        raise LeakageError(
            f"{violations:,} rows use seller history dated at or after the "
            f"product's own date. Recompute with a strict cutoff."
        )
