# Explainable AI Product Success Prediction for E-commerce

Final Year Project — Abdulaziz Naif Abdulaziz Al Jehmi (TP079131)
APD3F2605CS(AI), Asia Pacific University of Technology and Innovation

A web application that estimates how likely a product listing is to succeed on
an e-commerce marketplace and explains, factor by factor, what raises or lowers
that estimate. Built for small-scale sellers, using the Olist Brazilian
E-commerce dataset, XGBoost and SHAP.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

## Run the application

The trained model and processed data are included, so the app runs without
downloading the dataset or retraining:

```bash
streamlit run app/streamlit_app.py
```

## Rebuild from the raw data

Download the [Olist Brazilian E-commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
and place the nine CSV files in `data/raw/`. Then:

```bash
python -m src.data_prep           # build the labelled product table
python -m src.verify_ir_figures   # check the dataset figures reported in the IR
python -m src.report_figures      # data figures for the report
python -m src.train               # train, compare and select the model
python -m src.explain             # SHAP analysis and the saved explainer
python -m src.sensitivity         # label sensitivity to the observation window
python -m src.uncertainty         # confidence intervals for the test metrics
pytest                            # run the test suite
```

The full sequence takes about five minutes on a laptop.

## Project structure

| Path | Contents |
| --- | --- |
| `app/streamlit_app.py` | Seller interface |
| `app/ui.py` | Interface styling, illustrations and HTML components |
| `.streamlit/config.toml` | Interface theme |
| `src/config.py` | Paths, thresholds and settings |
| `src/data_prep.py` | Data joining, product aggregation and success label |
| `src/seller_history.py` | Seller-history features |
| `src/features.py` | Feature sets and preprocessing pipeline |
| `src/leakage_check.py` | Checks that every feature is known before listing |
| `src/train.py` | Model training, selection and calibration |
| `src/evaluate.py` | Evaluation metrics |
| `src/calibration.py` | Probability calibration |
| `src/explain.py` | SHAP explanations |
| `src/insights.py` | Marketplace-level insights shown in the app |
| `src/currency.py` | Price currency conversion |
| `src/verify_ir_figures.py` | Verification of the IR dataset figures |
| `src/report_figures.py` | Report figures from the data |
| `src/sensitivity.py` | Observation-window sensitivity analysis |
| `src/uncertainty.py` | Bootstrap confidence intervals |
| `tests/` | Unit, integration and interface tests |
| `data/raw/` | Olist CSV files (not included) |
| `data/processed/` | Labelled product table and train/test split |
| `data/reference/` | Monthly exchange rates used for currency conversion |
| `models/` | Trained model, calibration and SHAP explainer |
| `reports/figures/` | Generated figures |
| `reports/metrics/` | Generated results |

## Method summary

- **Success label.** A product is successful if, in its first six months after
  its first sale, its units sold reach the upper quartile and its mean review
  score is at least 4.
- **Features.** Only attributes known before listing: price, category, number
  of photos, title and description length, weight and package dimensions.
  Seller-history features were tested and not retained.
- **Models.** Logistic Regression, Random Forest and XGBoost, tuned with
  stratified 5-fold cross-validation on F1, with SMOTE and preprocessing fitted
  inside each training fold.
- **Selection.** Out-of-fold F1, with MCC breaking ties within one standard
  deviation. Selected model: XGBoost.
- **Calibration.** Platt scaling, so the displayed estimate is a probability.
- **Explanation.** TreeSHAP values grouped into seller-friendly factors and
  shown in percentage points for each listing; a second view shows which
  factors matter most across the whole marketplace.
- **Currency.** Prices can be entered in MYR, SAR, USD or BRL and are converted
  to BRL at fixed 2016–2018 average exchange rates (Federal Reserve H.10).

## Data licence

The Olist dataset is published on Kaggle under CC BY-NC-SA 4.0 and is used
here for non-commercial academic purposes.
