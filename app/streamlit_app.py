"""Seller-facing Streamlit interface."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app import ui
from src import categories as cats
from src import currency as fx
from src import insights
from src.explain import ListingExplainer, chart_rows

st.set_page_config(page_title="Listing success check", layout="wide")

QUICK, FULL = "Quick check (3 questions)", "Full check"
PHOTOS_HELP = ("How many photos the listing will show. Only the number is used, "
               "not the photos themselves.")


@st.cache_resource(show_spinner="Loading the model...")
def load_explainer() -> ListingExplainer:
    return ListingExplainer()


def nan_if_none(v):
    return np.nan if v is None else float(v)


def html(block: str) -> None:
    st.markdown(block, unsafe_allow_html=True)


def bar_chart(df: pd.DataFrame, value: str, label: str, title: str, fmt: str,
              rule: float | None = None) -> alt.Chart:
    base = alt.Chart(df).encode(
        y=alt.Y(f"{label}:N", sort=None, title=None, axis=alt.Axis(labelLimit=320, labelPadding=10)),
        tooltip=[alt.Tooltip(f"{label}:N", title="Factor" if label == "factor" else "Category"),
                 alt.Tooltip(f"{value}:Q", title=title, format=fmt)],
    )
    domain = [0, float(df[value].max()) * 1.15]
    colour = (alt.condition(f"datum.{value} >= {rule}", alt.value(ui.INDIGO), alt.value("#CBD5E1"))
              if rule is not None else alt.value(ui.INDIGO))
    bars = base.mark_bar(cornerRadius=6, height=20).encode(
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=domain)), color=colour)
    text = base.mark_text(align="left", dx=6, color="#475569", fontSize=12, fontWeight=600).encode(
        x=alt.X(f"{value}:Q"), text=alt.Text(f"{value}:Q", format=fmt))
    layers = bars + text
    if rule is not None:
        layers += alt.Chart(pd.DataFrame({"x": [rule]})).mark_rule(
            color="#F43F5E", strokeDash=[6, 4], strokeWidth=2).encode(x="x:Q")
    return (layers.properties(height=34 * len(df) + 50, background="transparent")
            .configure(font="Inter, system-ui, sans-serif").configure_view(stroke=None)
            .configure_axis(labelColor="#334155", titleColor="#64748B", labelFontSize=12.5,
                            titleFontSize=12, titleFontWeight=500, gridColor="#EEF2F7",
                            domain=False, tickColor="#E2E8F0")
            .configure_axisY(grid=False, ticks=False))


def market_insights() -> None:
    html(ui.section("spark", "What sells on this marketplace",
                    f"Patterns the model learned from {ref['n_train']:,} products sold on Olist "
                    "between 2016 and 2018, across the whole marketplace."))
    importance = insights.factor_importance()
    if importance.empty:
        st.info("Run the explanation step to generate the marketplace insights.")
        return

    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        html(ui.section("bars", "What the model relies on most",
                        "Share of the total effect of the seven factors, averaged over all "
                        "training products."))
        st.altair_chart(bar_chart(importance, "share", "factor", "Share of effect (%)", ".1f"),
                        use_container_width=True, theme=None)
    with c2:
        html(ui.section("gauge", "Which way each factor pushes"))
        lines = [f"{row.factor} ({row.share:.0f}%): {insights.factor_direction(row.key)}"
                 for row in importance.itertuples()]
        html(ui.advice("neutral", "dot", "Across all products", lines))

    st.write("")
    rates, overall = insights.category_success()
    html(ui.section("layers", "Success rate by category",
                    f"Share of products that met the success definition, for categories with at "
                    f"least {insights.MIN_CATEGORY_PRODUCTS} training products. The dashed line "
                    f"is the marketplace average ({overall:.0f}%); categories at or above it "
                    "are highlighted."))
    st.altair_chart(bar_chart(rates, "rate", "category", "Products that succeeded (%)", ".0f",
                              rule=overall), use_container_width=True, theme=None)
    st.write("")
    html(ui.note("These are patterns in one Brazilian marketplace, not proven causes. Use them "
                 "to understand what the model pays attention to, then check your own listing."))


ex = load_explainer()
ref = ex.ref
med = ref["medians"]
categories = ref["categories"]

html(ui.CSS)
html(ui.hero(ref["n_train"], ex.member.shape[1]))
check_tab, market_tab = st.tabs(["Check a listing", "Market insights"])

with market_tab:
    market_insights()
    html(ui.FOOTER)

with check_tab:
    html(ui.steps())

    left, right = st.columns([1.15, 1], gap="large")

    title = description = ""
    weight = length = height = width = None
    sold, rating, on_time = 0, None, None

    with left:
        html(ui.section("edit", "Your product", "Enter what you know before you list it."))
        mode = st.radio(
            "How much do you want to enter?", [QUICK, FULL], index=1, horizontal=True, key="mode",
            help="The quick check assumes a typical listing for everything it does not ask.",
        )
        quick = mode == QUICK

        with st.form("listing"):
            category = st.selectbox(
                "Product category", cats.ordered(categories), index=None, key="category",
                format_func=cats.option_label,
                placeholder="Type what you sell, e.g. towel, phone case, perfume",
                help="Type a product or a category name to search the list.",
            )
            c1, c2 = st.columns([1.5, 1])
            cur = c2.selectbox(
                "Currency", fx.CURRENCIES, index=0, key="currency", format_func=fx.NAMES.get,
                help="Your price is converted to Brazilian reais, the currency the model "
                     "learned from, at the average exchange rate of 2016-2018.",
            )
            price = c1.number_input(
                "Selling price", min_value=0.1,
                value=float(round(fx.from_brl(med["price"], fx.CURRENCIES[0]), 2)),
                step=1.0, format="%.2f", key="price",
            )
            if quick:
                photos = st.number_input(
                    "Number of photos", min_value=0, max_value=30,
                    value=int(med["product_photos_qty"]), step=1, key="photos", help=PHOTOS_HELP,
                )
                st.caption("Title, description, weight and package size are assumed to be "
                           "typical. Switch to the full check to describe your own listing.")
            else:
                title = st.text_input(
                    "Product title", key="title",
                    placeholder="Paste your title. Only its length is used.",
                )
                description = st.text_area(
                    "Product description", key="description", height=110,
                    placeholder="Paste your description. Only its length is used.",
                )
                c3, c4 = st.columns(2)
                photos = c3.number_input(
                    "Number of photos", min_value=0, max_value=30,
                    value=int(med["product_photos_qty"]), step=1, key="photos", help=PHOTOS_HELP,
                )
                weight = c4.number_input(
                    "Product weight (grams)", min_value=1,
                    value=int(med["product_weight_g"]), step=50, key="weight",
                )
                with st.expander("Package size, optional"):
                    st.caption("Leave empty if you do not know yet; a typical size is assumed.")
                    d1, d2, d3 = st.columns(3)
                    length = d1.number_input("Length (cm)", min_value=1, value=None, key="length")
                    height = d2.number_input("Height (cm)", min_value=1, value=None, key="height")
                    width = d3.number_input("Width (cm)", min_value=1, value=None, key="width")

                if ex.uses_seller_history:
                    st.subheader("Your selling history")
                    sold = st.number_input(
                        "How many different products have you sold before?", min_value=0,
                        value=0, step=1, key="sold",
                    )
                    h1, h2 = st.columns(2)
                    rating = h1.number_input(
                        "Your average customer rating (1 to 5)", min_value=1.0, max_value=5.0,
                        value=None, step=0.1, key="rating",
                        help="Leave empty if you have no reviews yet.",
                    )
                    on_time = h2.number_input(
                        "Orders delivered on time (%)", min_value=0, max_value=100,
                        value=None, step=1, key="on_time",
                        help="Leave empty if you have no completed deliveries yet.",
                    )

            submitted = st.form_submit_button("Check my listing", type="primary")

        if submitted and category is None:
            st.error("Choose a product category first. Type what you sell to find it.")
            submitted = False

    if submitted:
        new_seller = int(sold) == 0
        record = {
            "price": fx.to_brl(price, cur),
            "product_photos_qty": float(photos),
            "product_description_lenght": float(len(description)) if description else np.nan,
            "product_name_lenght": float(len(title)) if title else np.nan,
            "product_weight_g": nan_if_none(weight),
            "product_length_cm": nan_if_none(length),
            "product_height_cm": nan_if_none(height),
            "product_width_cm": nan_if_none(width),
            "product_category_name_english": category,
        }
        if ex.uses_seller_history:
            record |= {
                "seller_prior_avg_review": np.nan if new_seller else nan_if_none(rating),
                "seller_prior_on_time_rate": np.nan if new_seller or on_time is None else on_time / 100,
                "seller_prior_product_count": float(sold),
                "seller_is_new": int(new_seller),
            }
        previous = st.session_state.get("result")
        st.session_state["previous_probability"] = previous["probability"] if previous else None
        st.session_state["result"] = ex.explain(record, price_text=fx.describe(price, cur))
        st.session_state["quick"] = quick
        st.session_state["outside_range"] = ex.outside_training_range(record)
        st.session_state["ignored_history"] = (
            ex.uses_seller_history and new_seller and (rating is not None or on_time is not None)
        )

    with right:
        html(ui.section("gauge", "Your result", "Updated every time you press Check my listing."))
        if "result" not in st.session_state:
            html(ui.empty_state())
            st.stop()

        result = st.session_state["result"]
        p, base = result["probability"], result["base_rate"]
        summary = result["summary"]
        html(ui.result_card(p, base, result["band"]))

        prev = st.session_state.get("previous_probability")
        if prev is not None:
            st.caption(f"Your previous check: {100 * prev:.0f}%. This check: {100 * p:.0f}% "
                       f"({100 * (p - prev):+.0f} points).")
        if st.session_state.get("quick"):
            st.caption("Quick check: factors you did not enter were assumed typical.")
        outside = st.session_state.get("outside_range")
        if outside:
            st.warning(f"{', '.join(outside)}: outside the range of products the model "
                       "learned from, so this estimate is less reliable.")
        if st.session_state.get("ignored_history"):
            st.caption("You entered 0 products sold before, so the rating and on-time "
                       "figures were treated as no history yet.")

    st.write("")
    html(ui.section("bars", "What is driving it",
                    "Each bar shows how many percentage points a factor moves your estimate."))
    rows = chart_rows(result)
    if rows:
        df = pd.DataFrame(rows)
        df["bar"] = df["label"] + "  ·  " + df["value"]
        df["text"] = df["effect"].map(lambda v: f"{v:+.1f}")
        order = df["bar"].tolist()
        lim = float(df["effect"].abs().max()) * 1.3 + 0.5
        enc = alt.Chart(df).encode(
            y=alt.Y("bar:N", sort=order, title=None,
                    axis=alt.Axis(labelLimit=340, labelPadding=10)),
            tooltip=[alt.Tooltip("label:N", title="Factor"),
                     alt.Tooltip("value:N", title="Value"),
                     alt.Tooltip("effect:Q", title="Points", format="+.1f")],
        )
        bars = enc.mark_bar(cornerRadius=6, height=22).encode(
            x=alt.X("effect:Q", title="Effect on the estimated chance (percentage points)",
                    scale=alt.Scale(domain=[-lim, lim])),
            color=alt.Color("kind:N", legend=None,
                            scale=alt.Scale(domain=list(ui.CHART),
                                            range=list(ui.CHART.values()))),
        )
        text_style = dict(baseline="middle", color="#475569", fontSize=12, fontWeight=600)
        labels = enc.mark_text(align="left", dx=6, **text_style).encode(
            x=alt.X("effect:Q"), text="text:N",
        ).transform_filter("datum.effect >= 0")
        labels_neg = enc.mark_text(align="right", dx=-6, **text_style).encode(
            x=alt.X("effect:Q"), text="text:N",
        ).transform_filter("datum.effect < 0")
        zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
            color="#94A3B8", strokeWidth=1.5).encode(x="x:Q")
        chart = (
            (bars + labels + labels_neg + zero)
            .properties(height=44 * len(df) + 50, background="transparent")
            .configure(font="Inter, system-ui, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor="#334155", titleColor="#64748B", labelFontSize=12.5,
                            titleFontSize=12, titleFontWeight=500, gridColor="#EEF2F7",
                            domain=False, tickColor="#E2E8F0")
            .configure_axisY(grid=False, ticks=False)
        )
        st.altair_chart(chart, use_container_width=True, theme=None)
        st.caption("Green raises the estimate, red lowers it, grey shows factors you did not "
                   "enter. Hover a bar for details.")
    else:
        st.write("No single factor moves this estimate by more than half a point.")

    st.write("")
    a1, a2 = st.columns(2, gap="medium")
    with a1:
        html(ui.advice("change", "wrench", "What you could change", summary["change"],
                       none="Nothing you can change before listing is lowering this "
                            "estimate noticeably."))
    with a2:
        html(ui.advice("favour", "thumb", "Working in your favour", summary["favour"],
                       none="No single factor is raising this estimate noticeably."))

    extra = [(t, x) for t, x in (
        ("Little effect", [summary["little"]] if summary["little"] else []),
        ("From your selling history", summary["history"]),
        ("Not entered", [summary["not_entered"]] if summary["not_entered"] else []),
    ) if x]
    if extra:
        st.write("")
        for col, (t, x) in zip(st.columns(len(extra), gap="medium"), extra):
            with col:
                html(ui.advice("neutral", "history" if "history" in t else "dot", t, x))

    st.write("")
    html(ui.note(summary["caveat"]))
    st.write("")

    with st.expander("How this works"):
        st.markdown(
            f"""
    - **The model** learned from {ref['n_train']:,} products sold on Olist, a Brazilian
      marketplace, between 2016 and 2018. A product counted as successful if, in its
      first six months, it sold as much as the top quarter of products **and** kept an
      average review of at least 4 out of 5.
    - **What it looks at:** only what you know before listing — price, category,
      photos, title and description length, weight and package size. Adding the
      seller's own history was tested and did not improve the estimates.
    - **Your price** is converted to Brazilian reais, the currency the model learned
      from, at the average exchange rate over the same 2016–2018 period
      (US dollar {fx.BRL_PER['USD']:.2f}, ringgit {fx.BRL_PER['MYR']:.2f},
      Saudi riyal {fx.BRL_PER['SAR']:.2f} reais).
    - **The estimate** is a calibrated probability: across many listings, those shown
      as 20% succeeded about 20% of the time in testing.
    - **The breakdown** uses SHAP, which splits the model's estimate into one share per
      factor. Each bar shows how many percentage points that factor moves this estimate.
    - **Limits.** The model ranks listings only modestly better than chance
      (ROC-AUC {ref['test_roc_auc']:.2f}). It describes patterns in one Brazilian
      marketplace, not guaranteed causes, and knows nothing about demand, competition,
      search ranking or promotion. Use it to compare versions of your listing, not as
      a forecast.
    """
        )

    html(ui.FOOTER)
