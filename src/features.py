"""The pre-listing feature set and its preprocessing pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .leakage_check import check_feature_set

PRODUCT_NUMERIC = [
    "price",
    "product_photos_qty",
    "product_description_lenght",
    "product_name_lenght",
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]
CATEGORICAL = ["product_category_name_english"]

SELLER = [
    "seller_prior_avg_review",
    "seller_prior_on_time_rate",
    "seller_prior_product_count",
    "seller_is_new",
]

FEATURE_SETS = {
    "product": PRODUCT_NUMERIC + CATEGORICAL,
    "product+seller": PRODUCT_NUMERIC + SELLER + CATEGORICAL,
}

TARGET = "is_successful"

SELLER_ALLOWLIST = set(SELLER)


def split_xy(df: pd.DataFrame, feature_set: str) -> tuple[pd.DataFrame, pd.Series]:
    """X and y for one feature set, after asserting prediction-time validity."""
    cols = FEATURE_SETS[feature_set]
    check_feature_set(cols, allow=SELLER_ALLOWLIST)
    return df[cols].copy(), df[TARGET].astype(int).copy()


class Winsoriser(BaseEstimator, TransformerMixin):
    """Caps each column at Q3 + k*IQR, with the fence learned in fit()."""

    def __init__(self, multiplier: float = C.IQR_MULTIPLIER):
        self.multiplier = multiplier

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        self.fence_ = q3 + self.multiplier * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.fence_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(columns: list[str], scale: bool) -> ColumnTransformer:
    numeric = [c for c in columns if c not in CATEGORICAL]
    capped = [c for c in numeric if c in C.WINSORISE_COLUMNS]
    plain = [c for c in numeric if c not in C.WINSORISE_COLUMNS]
    cats = [c for c in columns if c in CATEGORICAL]

    def numeric_pipe(winsorise: bool) -> Pipeline:
        steps = [("impute", SimpleImputer(strategy="median"))]
        if winsorise:
            steps.append(("winsorise", Winsoriser()))
        if scale:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)

    transformers = []
    if capped:
        transformers.append(("capped", numeric_pipe(True), capped))
    if plain:
        transformers.append(("num", numeric_pipe(False), plain))
    if cats:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value=C.UNKNOWN_CATEGORY)),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="infrequent_if_exist",
                                min_frequency=C.MIN_CATEGORY_FREQUENCY,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cats,
            )
        )

    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
