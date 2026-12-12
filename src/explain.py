"""SHAP explanations of the selected model, for one listing and for the whole dataset."""

from __future__ import annotations

import json
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import config as C
from .calibration import calibrate, sigmoid
from .categories import name as category_name

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

EXPLAINER_PATH = C.MODELS_DIR / "shap_explainer.joblib"
REFERENCE_PATH = C.MODELS_DIR / "explanation_reference.json"
CATEGORY_PREFIX = "product_category_name_english"

GROUPS = [
    ("price", "Selling price", ["price"], True),
    ("photos", "Number of photos", ["product_photos_qty"], True),
    ("description", "Description length", ["product_description_lenght"], True),
    ("title", "Title length", ["product_name_lenght"], True),
    ("weight", "Product weight", ["product_weight_g"], True),
    ("package", "Package size", ["product_length_cm", "product_height_cm", "product_width_cm"], True),
    ("category", "Product category", CATEGORY_PREFIX, True),
    ("rating", "Your average rating", ["seller_prior_avg_review"], False),
    ("on_time", "Your on-time delivery rate", ["seller_prior_on_time_rate"], False),
    ("experience", "Your selling experience", ["seller_prior_product_count", "seller_is_new"], False),
]
LABELS = {k: label for k, label, _, _ in GROUPS}
ADJUSTABLE = {k: adj for k, _, _, adj in GROUPS}

SURVEY_ADJUSTABLE_PCT = {
    "description": 36.7, "price": 33.3, "photos": 30.0,
    "package": 20.0, "weight": 20.0, "category": 16.7,
}

TREND_WORDS = {
    "price": ("higher prices", "lower prices"),
    "photos": ("more photos", "fewer photos"),
    "description": ("longer descriptions", "shorter descriptions"),
    "title": ("longer titles", "shorter titles"),
    "weight": ("heavier products", "lighter products"),
    "rating": ("higher seller ratings", "lower seller ratings"),
    "on_time": ("higher on-time rates", "lower on-time rates"),
    "experience": ("more selling experience", "less selling experience"),
}
TREND_COLUMN = {
    "price": "price", "photos": "product_photos_qty",
    "description": "product_description_lenght", "title": "product_name_lenght",
    "weight": "product_weight_g", "rating": "seller_prior_avg_review",
    "on_time": "seller_prior_on_time_rate", "experience": "seller_prior_product_count",
}
TREND_MIN_RHO = 0.3
LITTLE_EFFECT_PP = 0.5


NUMERIC_INPUTS = ["price", "product_photos_qty", "product_description_lenght",
                  "product_name_lenght", "product_weight_g", "product_length_cm",
                  "product_height_cm", "product_width_cm"]


def training_ranges() -> dict[str, tuple[float, float]]:
    """Minimum and maximum of each numeric input in the training set."""
    split_path = C.DATA_PROCESSED / "split.json"
    if not (C.PRODUCT_TABLE.exists() and split_path.exists()):
        return {}
    df = pd.read_parquet(C.PRODUCT_TABLE)
    train = df[df["product_id"].isin(set(json.loads(split_path.read_text())["train"]))]
    return {c: (float(train[c].min()), float(train[c].max())) for c in NUMERIC_INPUTS}


def load_bundle() -> dict:
    return joblib.load(C.MODELS_DIR / "best_model.joblib")


def _belongs(name: str, cols) -> bool:
    return name.startswith(cols) if isinstance(cols, str) else name in cols


class ListingExplainer:
    """Explains the selected model's calibrated estimate for one listing."""

    def __init__(self, bundle: dict | None = None, reference: dict | None = None):
        self.bundle = bundle or load_bundle()
        pipe = self.bundle["pipeline"]
        self.prep = pipe.named_steps["prep"]
        self.model = pipe.named_steps["model"]
        self.features = self.bundle["features"]
        self.cal = self.bundle["calibration"]
        self.ref = self.bundle["reference"]
        self.base_rate = float(self.ref["base_rate"])

        self.names = list(self.prep.get_feature_names_out())
        self.groups = [k for k, _, cols, _ in GROUPS if any(_belongs(n, cols) for n in self.names)]
        self.member = self._map_columns()
        self.uses_seller_history = "experience" in self.groups

        self.explainer = None
        if EXPLAINER_PATH.exists():
            try:
                self.explainer = joblib.load(EXPLAINER_PATH)
            except Exception:
                self.explainer = None
        if self.explainer is None:
            self.explainer = shap.TreeExplainer(self.model)
        self.explainer.shap_values(self.prep.transform(self.frame(self.typical_listing())))
        self.expected = float(np.ravel(self.explainer.expected_value)[0])

        if reference is None and REFERENCE_PATH.exists():
            reference = json.loads(REFERENCE_PATH.read_text())
        self.trends = (reference or {}).get("trends", {})
        self.ranges = training_ranges()

    def _map_columns(self) -> np.ndarray:
        cols_of = {k: cols for k, _, cols, _ in GROUPS}
        M = np.zeros((len(self.names), len(self.groups)))
        for j, key in enumerate(self.groups):
            for i, name in enumerate(self.names):
                if _belongs(name, cols_of[key]):
                    M[i, j] = 1
        unassigned = [n for n, row in zip(self.names, M) if row.sum() != 1]
        if unassigned:
            raise ValueError(f"Columns not mapped to exactly one group: {unassigned}")
        return M

    def outside_training_range(self, record: dict) -> list[str]:
        """Factors whose entered value lies outside the values the model was trained on."""
        out = []
        for key in self.groups:
            for col in INPUTS[key]:
                v = record.get(col)
                if col not in self.ranges or not isinstance(v, (int, float)) or np.isnan(v):
                    continue
                lo, hi = self.ranges[col]
                if v < lo or v > hi:
                    out.append(LABELS[key])
                    break
        return out

    def typical_listing(self) -> dict:
        """Training medians and the most common category."""
        rec = dict(self.ref["medians"])
        rec["product_category_name_english"] = self.ref["categories"][0]
        return rec

    def frame(self, records) -> pd.DataFrame:
        df = pd.DataFrame(records if isinstance(records, list) else [records])
        return df.reindex(columns=self.features)

    def contributions(self, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
        """Grouped SHAP values in raw log-odds, and the model's raw margin."""
        Xt = self.prep.transform(X)
        sv = np.asarray(self.explainer.shap_values(Xt))
        grouped = sv @ self.member
        margin = self.expected + sv.sum(axis=1)
        return pd.DataFrame(grouped, columns=self.groups, index=X.index), margin

    def _calibrated(self, margin: float) -> float:
        return float(np.ravel(calibrate(sigmoid(margin), self.cal))[0])

    def probability(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability -- the number a seller sees."""
        raw = self.bundle["pipeline"].predict_proba(X)[:, 1]
        return calibrate(raw, self.cal)

    def explain(self, record: dict, price_text: str | None = None) -> dict:
        """Estimate and explanation for one listing; price must be in BRL."""
        X = self.frame(record)
        grouped, margin = self.contributions(X)
        g, m = grouped.iloc[0], float(margin[0])
        p = self._calibrated(m)

        factors = []
        for key in self.groups:
            without = self._calibrated(m - g[key])
            pp = 100 * (p - without)
            factors.append({
                "key": key,
                "label": LABELS[key],
                "adjustable": ADJUSTABLE[key],
                "assumed": is_assumed(key, record),
                "shap_logodds": float(g[key]),
                "effect_pp": pp,
                "direction": ("raises" if pp > 0 else "lowers")
                if abs(pp) >= LITTLE_EFFECT_PP else "little effect",
                "value": (price_text if key == "price" and price_text
                          else describe_value(key, record)),
                "hint": self.hint(key),
            })
        factors.sort(key=lambda f: -abs(f["effect_pp"]))

        pooled = [f for f in factors if f["assumed"]]
        assumed = None
        if pooled:
            m_without = m - sum(g[f["key"]] for f in pooled)
            assumed = {
                "labels": [f["label"] for f in pooled],
                "effect_pp": 100 * (p - self._calibrated(m_without)),
            }

        ratio = p / self.base_rate
        band = ("higher than typical" if ratio >= 1.25
                else "lower than typical" if ratio <= 0.8 else "about typical")
        return {
            "probability": p,
            "base_rate": self.base_rate,
            "band": band,
            "factors": factors,
            "assumed": assumed,
            "summary": summarise(p, self.base_rate, band, factors, assumed,
                                 self.ref.get("test_roc_auc")),
        }

    def hint(self, key: str) -> str:
        """Direction hints only for factors the seller can change."""
        if not ADJUSTABLE.get(key):
            return ""
        t = self.trends.get(key)
        if not t or abs(t["rho"]) < TREND_MIN_RHO:
            return ""
        more, less = TREND_WORDS[key]
        return (f"In the data the model learned from, listings with "
                f"{more if t['rho'] > 0 else less} tended to score higher.")


def describe_value(key: str, r: dict) -> str:
    def num(col):
        v = r.get(col)
        return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)

    if key == "price":
        return f"BRL {num('price'):,.2f}" if num("price") is not None else "not given"
    if key == "photos":
        n = num("product_photos_qty")
        return f"{n:.0f} photo{'s' if n != 1 else ''}" if n is not None else "not given"
    if key == "description":
        n = num("product_description_lenght")
        return f"{n:,.0f} characters" if n is not None else "typical length assumed"
    if key == "title":
        n = num("product_name_lenght")
        return f"{n:,.0f} characters" if n is not None else "typical length assumed"
    if key == "weight":
        n = num("product_weight_g")
        return f"{n:,.0f} g" if n is not None else "typical weight assumed"
    if key == "package":
        dims = [num(c) for c in ("product_length_cm", "product_height_cm", "product_width_cm")]
        if None in dims:
            return "typical size assumed" if all(d is None for d in dims) else "partly given, rest assumed"
        return " x ".join(f"{d:.0f}" for d in dims) + " cm"
    if key == "category":
        c = r.get("product_category_name_english")
        return category_name(c) if c else "not given"
    if key == "rating":
        n = num("seller_prior_avg_review")
        return f"{n:.1f} / 5" if n is not None else "no reviews yet"
    if key == "on_time":
        n = num("seller_prior_on_time_rate")
        return f"{100 * n:.0f}% on time" if n is not None else "no deliveries yet"
    if key == "experience":
        n = num("seller_prior_product_count")
        return "new seller" if not n else f"{n:.0f} products sold before"
    return ""


def _points(pp: float) -> str:
    a = abs(pp)
    return "less than 1 point" if a < 1 else f"about {a:.0f} point{'s' if round(a) != 1 else ''}"


INPUTS = {
    "price": ["price"], "photos": ["product_photos_qty"],
    "description": ["product_description_lenght"], "title": ["product_name_lenght"],
    "weight": ["product_weight_g"],
    "package": ["product_length_cm", "product_height_cm", "product_width_cm"],
    "category": ["product_category_name_english"],
    "rating": ["seller_prior_avg_review"], "on_time": ["seller_prior_on_time_rate"],
    "experience": ["seller_prior_product_count"],
}


def is_assumed(key: str, r: dict) -> bool:
    """True when the seller entered none of this factor's inputs."""
    if key in ("rating", "on_time", "experience"):
        return False
    def missing(v):
        return v is None or (isinstance(v, float) and np.isnan(v)) or v == ""
    return all(missing(r.get(c)) for c in INPUTS[key])


def summarise(p, base, band, factors, assumed, roc_auc) -> dict:
    headline = (f"Estimated chance of success: {100 * p:.0f}%. "
                f"A typical listing in this marketplace: {100 * base:.0f}%. "
                f"This listing is {band}.")
    verb = {"raises": "raising", "lowers": "lowering"}
    change, favour, history = [], [], []
    small = [f["label"] for f in factors if f["direction"] == "little effect" and not f["assumed"]]
    little = (f"{', '.join(small)}: little effect on this estimate (under half a point)."
              if small else "")
    for f in factors:
        if f["direction"] == "little effect" or f["assumed"]:
            continue
        line = f"{f['label']} ({f['value']}) is {verb[f['direction']]} the estimate by {_points(f['effect_pp'])}."
        if f["direction"] == "lowers" and f["adjustable"]:
            change.append((line + " " + f["hint"]).strip())
        elif f["direction"] == "raises":
            favour.append(line)
        else:
            history.append(line + " This is a pattern the model found in past sellers' "
                                  "data, not a judgement of your own track record.")
    not_entered = ""
    if assumed:
        names = ", ".join(assumed["labels"]).lower()
        names = names[0].upper() + names[1:]
        move = ("barely moves the estimate" if abs(assumed["effect_pp"]) < LITTLE_EFFECT_PP
                else f"{'raises' if assumed['effect_pp'] > 0 else 'lowers'} the estimate by "
                     f"{_points(assumed['effect_pp'])}")
        not_entered = (f"{names}: not entered, so a typical value was assumed. Together "
                       f"this {move}. Enter them in the full check to see their effect for "
                       f"your own listing.")
    auc = f" (ROC-AUC {roc_auc:.2f})" if roc_auc else ""
    caveat = ("This explains how the model reached its estimate, not what will happen in "
              f"the market. The model ranks listings only modestly better than chance{auc}, "
              "so treat it as guidance, not a forecast.")
    return {"headline": headline, "change": change, "favour": favour,
            "history": history, "little": little, "not_entered": not_entered,
            "caveat": caveat}


ASSUMED_LABEL = "Not entered (typical assumed)"


def chart_rows(result: dict, top: int = 8) -> list[dict]:
    """Rows for the factor chart: entered factors, plus one pooled row for assumed ones."""
    rows = [
        {"label": f["label"], "value": f["value"], "effect": round(f["effect_pp"], 2),
         "kind": "raises" if f["effect_pp"] > 0 else "lowers",
         "history": not f["adjustable"]}
        for f in result["factors"]
        if not f["assumed"]
    ][:top]
    a = result.get("assumed")
    if a:
        n = len(a["labels"])
        rows.append({"label": ASSUMED_LABEL, "value": f"{n} factor{'s' if n != 1 else ''}",
                     "effect": round(a["effect_pp"], 2), "kind": "assumed", "history": False})
    return rows


COLOURS = {"raises": "#2e7d32", "lowers": "#c62828", "assumed": "#9e9e9e"}


def plot_factors(result: dict, top: int = 8):
    """Matplotlib version of the seller chart, for the report figures."""
    rows = chart_rows(result, top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.5 * max(len(rows), 3) + 1.2))
    if not rows:
        ax.text(0.5, 0.5, "No single factor moves this estimate by more than half a point.",
                ha="center", va="center", fontsize=10)
        ax.axis("off")
        return fig
    vals = [r["effect"] for r in rows]
    labels = [f"{r['label']}{'  (your track record)' if r['history'] else ''}\n{r['value']}"
              for r in rows]
    ax.barh(range(len(rows)), vals, color=[COLOURS[r["kind"]] for r in rows])
    ax.set_yticks(range(len(rows)), labels, fontsize=8)
    ax.axvline(0, color="grey", lw=1)
    for i, v in enumerate(vals):
        ax.text(v + (0.15 if v >= 0 else -0.15), i, f"{v:+.1f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8)
    lim = max(abs(min(vals)), abs(max(vals))) * 1.35 + 0.5
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("Effect on the estimated chance (percentage points)")
    ax.set_title("What moved this estimate  (green raises it, red lowers it, grey: not entered)",
                 fontsize=9)
    fig.tight_layout()
    return fig


def _split_frames(df: pd.DataFrame):
    split = json.loads((C.DATA_PROCESSED / "split.json").read_text())
    return df[df["product_id"].isin(split["train"])], df[df["product_id"].isin(split["test"])]


def global_analysis() -> pd.DataFrame:
    import xgboost

    bundle = load_bundle()
    explainer = shap.TreeExplainer(bundle["pipeline"].named_steps["model"])
    joblib.dump(explainer, EXPLAINER_PATH)
    ex = ListingExplainer(bundle, reference={})

    df = pd.read_parquet(C.PRODUCT_TABLE)
    train, test = _split_frames(df)
    X_tr = train[ex.features]
    grouped, margin = ex.contributions(X_tr)

    Xt = ex.prep.transform(df[ex.features])
    sv = np.asarray(ex.explainer.shap_values(Xt))
    model_margin = ex.model.predict(Xt, output_margin=True)
    native = ex.model.get_booster().predict(xgboost.DMatrix(Xt), pred_contribs=True)[:, :-1]
    fidelity = {
        "products_checked": int(len(df)),
        "max_additivity_error_logodds": float(np.abs(ex.expected + sv.sum(1) - model_margin).max()),
        "max_diff_vs_xgboost_native_treeshap": float(np.abs(native - sv).max()),
        "expected_value_logodds": ex.expected,
    }
    (C.METRICS_DIR / "shap_fidelity.json").write_text(json.dumps(fidelity, indent=2))

    trends = {}
    for key, col in TREND_COLUMN.items():
        if key not in ex.groups:
            continue
        x = X_tr[col]
        ok = x.notna()
        rho = pd.Series(x[ok].values).corr(pd.Series(grouped.loc[ok, key].values), method="spearman")
        trends[key] = {"column": col, "rho": round(float(rho), 3)}

    imp = grouped.abs().mean().rename("mean_abs_shap_logodds").to_frame()
    imp["share_pct"] = (100 * imp["mean_abs_shap_logodds"] / imp["mean_abs_shap_logodds"].sum()).round(1)
    imp["label"] = [LABELS[k] for k in imp.index]
    imp["seller_adjustable"] = [ADJUSTABLE[k] for k in imp.index]
    imp["survey_can_change_pct"] = [SURVEY_ADJUSTABLE_PCT.get(k) for k in imp.index]
    imp["trend_rho"] = [trends.get(k, {}).get("rho") for k in imp.index]
    imp = imp.sort_values("mean_abs_shap_logodds", ascending=False)
    imp.insert(0, "rank", range(1, len(imp) + 1))
    imp.round(4).to_csv(C.METRICS_DIR / "shap_global_importance.csv", index_label="key")

    REFERENCE_PATH.write_text(json.dumps({
        "trends": trends,
        "importance": imp["share_pct"].to_dict(),
    }, indent=2))
    ex.trends = trends

    X_te = test[ex.features]
    largest, n_shown = [], []
    for rec in X_te.to_dict("records"):
        fs = ex.explain(rec)["factors"]
        largest.append(max(abs(f["effect_pp"]) for f in fs))
        n_shown.append(sum(f["direction"] != "little effect" for f in fs))
    p_te = ex.probability(X_te)
    effects = {
        "test_listings": int(len(X_te)),
        "largest_factor_effect_pp": {"median": round(float(np.median(largest)), 2),
                                     "p90": round(float(np.percentile(largest, 90)), 2),
                                     "max": round(float(np.max(largest)), 2)},
        "factors_shown_per_listing_median": float(np.median(n_shown)),
        "calibrated_probability_pct": {"p10": round(100 * float(np.percentile(p_te, 10)), 1),
                                       "median": round(100 * float(np.median(p_te)), 1),
                                       "p90": round(100 * float(np.percentile(p_te, 90)), 1)},
        "bands": pd.Series([ex.explain(r)["band"] for r in X_te.head(0).to_dict("records")]).to_dict(),
    }
    ratio = p_te / ex.base_rate
    effects["bands"] = {
        "higher than typical": int((ratio >= 1.25).sum()),
        "about typical": int(((ratio > 0.8) & (ratio < 1.25)).sum()),
        "lower than typical": int((ratio <= 0.8).sum()),
    }
    (C.METRICS_DIR / "explanation_effect_sizes.json").write_text(json.dumps(effects, indent=2))
    print("Effect sizes on the test set:", json.dumps(effects))

    _plot_global(imp)
    _plot_beeswarm(grouped, X_tr, ex)
    _plot_examples(test, ex)

    print(imp[["rank", "label", "share_pct", "seller_adjustable", "survey_can_change_pct", "trend_rho"]]
          .to_string(index=False))
    print(f"\nFidelity: additivity error {fidelity['max_additivity_error_logodds']:.2e} | "
          f"difference from XGBoost's own TreeSHAP {fidelity['max_diff_vs_xgboost_native_treeshap']:.2e} "
          f"| {fidelity['products_checked']:,} products")
    return imp


def _plot_global(imp: pd.DataFrame) -> None:
    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    colors = ["#1f77b4" if a else "#9e9e9e" for a in d["seller_adjustable"]]
    ax.barh(d["label"], d["share_pct"], color=colors)
    for i, (s, pct) in enumerate(zip(d["share_pct"], d["survey_can_change_pct"])):
        note = f"{s:.1f}%" + (f"   survey: {pct:.0f}% can change it" if pd.notna(pct) else "")
        ax.text(s + 0.3, i, note, va="center", fontsize=8)
    ax.set_xlim(0, d["share_pct"].max() * 1.9)
    ax.set_xlabel("Share of the model's total attribution (mean |SHAP|, training set)")
    ax.set_title("What the model relies on — blue: the seller can change it before listing",
                 fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(C.FIGURES_DIR / "fig_shap_global_importance.png", dpi=200)
    plt.close(fig)


def _plot_beeswarm(grouped: pd.DataFrame, X: pd.DataFrame, ex: ListingExplainer) -> None:
    data = np.column_stack([
        X[TREND_COLUMN[k]].values if k in TREND_COLUMN else np.full(len(X), np.nan)
        for k in ex.groups
    ]).astype(float)
    expl = shap.Explanation(values=grouped.values, base_values=np.full(len(X), ex.expected),
                            data=data, feature_names=[LABELS[k] for k in ex.groups])
    plt.figure()
    shap.plots.beeswarm(expl, max_display=len(ex.groups), show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    plt.title("Per-listing SHAP values, training set (log-odds; grey = not a single number)",
              fontsize=9)
    plt.tight_layout()
    plt.savefig(C.FIGURES_DIR / "fig_shap_beeswarm.png", dpi=200)
    plt.close("all")


def _plot_examples(test: pd.DataFrame, ex: ListingExplainer) -> None:
    X_te = test[ex.features]
    p = ex.probability(X_te)
    pick = int(np.argsort(p)[int(0.9 * len(p))])
    row = X_te.iloc[[pick]]
    grouped, _ = ex.contributions(row)

    expl = shap.Explanation(values=grouped.values[0], base_values=ex.expected,
                            data=np.array([describe_value(k, row.iloc[0].to_dict()) for k in ex.groups]),
                            feature_names=[LABELS[k] for k in ex.groups])
    plt.figure()
    shap.plots.waterfall(expl, max_display=len(ex.groups), show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    plt.title("TreeSHAP waterfall for one test listing (raw log-odds)", fontsize=9)
    plt.tight_layout()
    plt.savefig(C.FIGURES_DIR / "fig_shap_waterfall_example.png", dpi=200)
    plt.close("all")

    result = ex.explain(row.iloc[0].to_dict())
    fig = plot_factors(result)
    fig.savefig(C.FIGURES_DIR / "fig_seller_explanation_example.png", dpi=200)
    plt.close(fig)
    (C.METRICS_DIR / "explanation_example.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "factors"}
                   | {"factors": result["factors"]}, indent=2, default=float))


if __name__ == "__main__":
    global_analysis()
    print("\nSaved models/shap_explainer.joblib, models/explanation_reference.json")
    print("Saved reports/metrics/: shap_global_importance.csv, shap_fidelity.json, explanation_example.json")
    print("Saved reports/figures/: fig_shap_global_importance, fig_shap_beeswarm, "
          "fig_shap_waterfall_example, fig_seller_explanation_example")
