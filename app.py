from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.model_utils import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERICAL_COLUMNS,
    load_dataset,
    predict_price,
    train_models,
)


st.set_page_config(
    page_title="Ford Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
    .hero { background: linear-gradient(135deg, #eef6ff 0%, #ffffff 55%, #effaf5 100%);
            border: 1px solid #dbe7f3; border-radius: 20px; padding: 2rem 2.25rem;
            margin-bottom: 1.25rem; }
    .hero h1 { color: #17324d; font-size: 2.45rem; margin: 0 0 .35rem; }
    .hero p { color: #536779; font-size: 1.05rem; margin: 0; }
    .metric-card { background: #ffffff; border: 1px solid #e3ebf3; border-radius: 14px;
                   padding: 1rem 1.1rem; box-shadow: 0 2px 10px rgba(23,50,77,.04); }
    .metric-label { color: #6b7c8e; font-size: .82rem; }
    .metric-value { color: #17324d; font-size: 1.5rem; font-weight: 700; margin-top: .25rem; }
    .small-note { color: #6b7c8e; font-size: .88rem; }
    div[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e3ebf3;
        padding: 12px 14px; border-radius: 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = PROJECT_ROOT / "data" / "ford.csv"
DEFAULT_GBP_TO_INR = 127.3


@st.cache_data(show_spinner=False)
def cached_load(path: str, modified_time: float) -> pd.DataFrame:
    return load_dataset(path)


@st.cache_resource(show_spinner=False)
def cached_models(df: pd.DataFrame):
    return train_models(df)


def money(value_gbp: float, gbp_to_inr: float) -> str:
    return f"₹{value_gbp * gbp_to_inr:,.0f}"


def render_metric(label: str, value: str):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div></div>',
        unsafe_allow_html=True,
    )


st.markdown(
    '<div class="hero"><h1>🚘 Ford Used-Car Price Predictor</h1>'
    '<p>Explore the Ford dataset, compare encoding strategies, and estimate a fair selling price with Linear Regression.</p></div>',
    unsafe_allow_html=True,
)


with st.sidebar:
    st.header("Dashboard controls")
    uploaded_file = st.file_uploader("Upload a compatible ford.csv", type=["csv"])
    st.caption("Required: model, year, price, transmission, mileage, fuelType, tax, mpg, engineSize")
    gbp_to_inr = st.number_input(
        "GBP to INR conversion rate",
        min_value=1.0,
        value=DEFAULT_GBP_TO_INR,
        step=0.1,
        help="The source dataset is priced in GBP. Change this rate whenever you want to use a different conversion rate.",
    )
    st.caption(f"All dashboard prices are shown in rupees using £1 = ₹{gbp_to_inr:,.1f}.")
    st.divider()
    st.markdown("**Notebook alignment**")
    st.write("• 67/33 train–test split")
    st.write("• Random state: 42")
    st.write("• Linear Regression")
    st.write("• One-hot vs label encoding")


try:
    if uploaded_file is not None:
        df = load_dataset(uploaded_file)
        source_label = "Uploaded CSV"
    else:
        df = cached_load(str(DEFAULT_DATA), DEFAULT_DATA.stat().st_mtime)
        source_label = "Bundled ford.csv"
except Exception as exc:
    st.error(f"Unable to load the dataset: {exc}")
    st.stop()


with st.spinner("Training the notebook-aligned models…"):
    one_hot_result, label_result = cached_models(df)


with st.container():
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric("Rows", f"{len(df):,}")
    with c2:
        render_metric("Features", f"{len(FEATURE_COLUMNS)}")
    with c3:
        render_metric("One-hot R²", f"{one_hot_result.metrics['R²']:.3f}")
    with c4:
        render_metric("Median price", money(float(df["price"].median()), gbp_to_inr))

st.caption(f"Data source: {source_label} · Clean rows used: {len(df):,}")


tabs = st.tabs(["Predict price", "Model evaluation", "Explore the data", "Dataset"])


with tabs[0]:
    st.subheader("Estimate a Ford car’s selling price")
    st.write("Enter the car details below. The prediction uses the notebook’s one-hot encoding pipeline.")

    with st.form("prediction_form"):
        left, right = st.columns(2)
        models = sorted(df["model"].dropna().unique().tolist())
        transmissions = sorted(df["transmission"].dropna().unique().tolist())
        fuel_types = sorted(df["fuelType"].dropna().unique().tolist())
        with left:
            selected_model = st.selectbox("Ford model", models)
            selected_transmission = st.selectbox("Transmission", transmissions)
            selected_fuel = st.selectbox("Fuel type", fuel_types)
            year = st.number_input(
                "Manufacturing year", min_value=int(df["year"].min()),
                max_value=int(df["year"].max()) + 1, value=int(df["year"].median()), step=1
            )
        with right:
            mileage = st.number_input("Mileage", min_value=0, value=int(df["mileage"].median()), step=500)
            tax = st.number_input("Road tax", min_value=0, value=int(df["tax"].median()), step=5)
            mpg = st.number_input("Miles per gallon (MPG)", min_value=1.0, value=float(df["mpg"].median()), step=0.1)
            engine_size = st.number_input("Engine size (litres)", min_value=0.1, value=float(df["engineSize"].median()), step=0.1)
        submitted = st.form_submit_button("Predict selling price", type="primary", use_container_width=True)

    if submitted:
        values = {
            "model": selected_model,
            "year": year,
            "transmission": selected_transmission,
            "mileage": mileage,
            "fuelType": selected_fuel,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engine_size,
        }
        prediction_gbp = predict_price(one_hot_result.model, values)
        low_gbp = prediction_gbp * 0.90
        high_gbp = prediction_gbp * 1.10
        st.success(f"Estimated selling price: {money(prediction_gbp, gbp_to_inr)}")
        st.info(f"Indicative range: {money(low_gbp, gbp_to_inr)} to {money(high_gbp, gbp_to_inr)}. The range is a simple ±10% display band, not a confidence interval.")


with tabs[1]:
    st.subheader("Model evaluation")
    st.write("Both models use the same train–test split, making the comparison fair and easy to reproduce from the notebook.")
    comparison = pd.DataFrame(
        [one_hot_result.metrics, label_result.metrics],
        index=[one_hot_result.name, label_result.name],
    )
    comparison_display = comparison.copy()
    comparison_display[["MAE", "RMSE"]] = comparison_display[["MAE", "RMSE"]] * gbp_to_inr
    st.dataframe(comparison_display.style.format({"R²": "{:.4f}", "Adjusted R²": "{:.4f}", "MAE": "₹{:,.0f}", "RMSE": "₹{:,.0f}"}), use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        metric_chart = comparison.reset_index(names="Encoding").melt(
            id_vars="Encoding", value_vars=["R²", "Adjusted R²"],
            var_name="Metric", value_name="Score"
        )
        fig = px.bar(metric_chart, x="Metric", y="Score", color="Encoding", barmode="group",
                     color_discrete_sequence=["#2f80ed", "#70c1b3"], title="Goodness of fit")
        fig.update_layout(template="plotly_white", yaxis_range=[0, 1], legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        residuals = pd.DataFrame({
            "Actual price (₹)": one_hot_result.y_test.to_numpy() * gbp_to_inr,
            "Predicted price (₹)": one_hot_result.predictions * gbp_to_inr,
        })
        fig = px.scatter(residuals, x="Actual price (₹)", y="Predicted price (₹)",
                         opacity=.45, color_discrete_sequence=["#2f80ed"],
                         title="Actual vs predicted prices")
        min_value = float(residuals.min().min())
        max_value = float(residuals.max().max())
        fig.add_trace(go.Scatter(x=[min_value, max_value], y=[min_value, max_value],
                                 mode="lines", name="Perfect fit", line=dict(color="#ef8354", dash="dash")))
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)


with tabs[2]:
    st.subheader("Explore the Ford dataset")
    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        chart_df = df.assign(price_inr=df["price"] * gbp_to_inr)
        fig = px.histogram(chart_df, x="price_inr", nbins=50, marginal="box",
                           color_discrete_sequence=["#2f80ed"], title="Price distribution")
        fig.update_layout(template="plotly_white", xaxis_title="Price (₹)")
        st.plotly_chart(fig, use_container_width=True)
    with chart_col2:
        corr = chart_df[NUMERICAL_COLUMNS + ["price_inr"]].corr(numeric_only=True)
        corr = corr.rename(columns={"price_inr": "price (₹)"}, index={"price_inr": "price (₹)"})
        fig = px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                        title="Numeric feature correlations")
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    chart_col3, chart_col4 = st.columns(2)
    with chart_col3:
        fig = px.scatter(chart_df.sample(min(3500, len(chart_df)), random_state=42), x="mileage", y="price_inr",
                         color="fuelType", hover_data=["model", "year"], opacity=.55,
                         title="Mileage and price")
        fig.update_layout(template="plotly_white", yaxis_title="Price (₹)")
        st.plotly_chart(fig, use_container_width=True)
    with chart_col4:
        model_summary = chart_df.groupby("model", as_index=False)["price_inr"].median().sort_values("price_inr", ascending=False)
        fig = px.bar(model_summary, x="price_inr", y="model", orientation="h",
                     color="price_inr", color_continuous_scale="Blues", title="Median price by model")
        fig.update_layout(template="plotly_white", xaxis_title="Median price (₹)", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)


with tabs[3]:
    st.subheader("Dataset summary")
    summary_left, summary_right = st.columns(2)
    with summary_left:
        st.write("Preview")
        display_df = df.assign(price_inr=df["price"] * gbp_to_inr).rename(columns={"price": "price_gbp"})
        st.dataframe(display_df.head(10), use_container_width=True, hide_index=True)
    with summary_right:
        st.write("Descriptive statistics")
        st.dataframe(display_df.describe(include="all").transpose(), use_container_width=True)

    st.download_button(
        "Download cleaned dataset",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="ford_cleaned.csv",
        mime="text/csv",
    )

