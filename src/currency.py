"""Convert seller prices to Brazilian reais at fixed 2016-2018 average rates."""

from __future__ import annotations

import pandas as pd

from src import config as C

FX_FILE = C.ROOT / "data" / "reference" / "fx_monthly_2016_2018.csv"
SAR_PER_USD = 3.75

CURRENCIES = ("MYR", "SAR", "USD", "BRL")
NAMES = {
    "MYR": "RM · ringgit",
    "SAR": "SAR · riyal",
    "USD": "US$ · dollar",
    "BRL": "R$ · real",
}


def _rates() -> dict[str, float]:
    fx = pd.read_csv(FX_FILE)
    brl_per_usd = float(fx["brl_per_usd"].mean())
    brl_per_myr = float((fx["brl_per_usd"] / fx["myr_per_usd"]).mean())
    return {
        "MYR": brl_per_myr,
        "SAR": brl_per_usd / SAR_PER_USD,
        "USD": brl_per_usd,
        "BRL": 1.0,
    }


BRL_PER = _rates()


def to_brl(amount: float, currency: str) -> float:
    return float(amount) * BRL_PER[currency]


def from_brl(amount: float, currency: str) -> float:
    return float(amount) / BRL_PER[currency]


def describe(amount: float, currency: str) -> str:
    """How the price is shown back to the seller."""
    return f"{currency} {amount:,.2f}"
