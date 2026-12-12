"""Paths, thresholds and settings used across the project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"

for _d in (DATA_INTERIM, DATA_PROCESSED, MODELS_DIR, FIGURES_DIR, METRICS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

PRODUCT_TABLE = DATA_PROCESSED / "product_level_labelled.parquet"

FILES = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

ORDER_STATUS_KEPT = "delivered"
MIN_UNITS = 5
UNITS_QUANTILE = 0.75
REVIEW_THRESHOLD = 4.0
SINGLE_PRODUCT_ORDERS_ONLY = True
FIXED_WINDOW = True
OBSERVATION_MONTHS = 6
DATA_END = "2018-09-01"

IQR_MULTIPLIER = 1.5
WINSORISE_COLUMNS = ["price", "product_weight_g"]
UNKNOWN_CATEGORY = "unknown"
MIN_CATEGORY_FREQUENCY = 30

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
SCORING = "f1"
USE_SMOTE = True
TUNE_THRESHOLD = True
SELECTION_RULE = "f1_within_sd_then_mcc"
ABLATION_RULE = "seller_only_if_beyond_sd"
FORCE_FEATURE_SET = None
