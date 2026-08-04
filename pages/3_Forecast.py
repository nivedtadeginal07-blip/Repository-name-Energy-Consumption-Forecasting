import streamlit as st
import pandas as pd
import plotly.express as px
from prophet import Prophet

from utils.data_loader import load_data

# -----------------------
# Load Dataset
# -----------------------

df = load_data()

df = df.rename(
    columns={
        "Datetime": "ds",
        "DUQ_MW": "y"
    }
)

df["ds"] = pd.to_datetime(df["ds"])

# -----------------------
# Page Title
# -----------------------

st.title("📈 Energy Consumption Forecast")

st.write(
    "Predict future electricity demand using the Facebook Prophet model."
)

st.divider()

# -----------------------
# Forecast Period
# -----------------------

hours = st.selectbox(
    "Select Forecast Period",
    [24, 48, 72, 168]
)

# -----------------------
# Generate Forecast
# -----------------------

if st.button("🚀 Generate Forecast"):

    with st.spinner("Training Prophet Model..."):

        model = Prophet()

        model.fit(df)

        future = model.make_future_dataframe(
            periods=hours,
            freq="h"
        )

        forecast = model.predict(future)

    st.success("Forecast Generated Successfully!")

    st.divider()

    # -----------------------
    # Forecast Metrics
    # -----------------------

    avg = forecast["yhat"].tail(hours).mean()
    maximum = forecast["yhat"].tail(hours).max()
    minimum = forecast["yhat"].tail(hours).min()

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Forecast", f"{avg:.2f} MW")
    col2.metric("Maximum Forecast", f"{maximum:.2f} MW")
    col3.metric("Minimum Forecast", f"{minimum:.2f} MW")

    st.divider()

    # -----------------------
    # Forecast Graph
    # -----------------------

    st.subheader("📈 Forecast Visualization")

    forecast_plot = forecast.tail(hours)

    fig = px.line(
        forecast_plot,
        x="ds",
        y=["yhat", "yhat_upper", "yhat_lower"],
        labels={
            "value": "Energy (MW)",
            "variable": "Forecast",
            "ds": "Date & Time"
        },
        title="Energy Forecast with Confidence Interval"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # -----------------------
    # Forecast Table
    # -----------------------

    table = forecast[["ds", "yhat"]].tail(hours)

    table.columns = [
        "Date & Time",
        "Predicted Energy (MW)"
    ]

    with st.expander("📋 View Forecast Table"):

        st.dataframe(
            table,
            use_container_width=True
        )

    st.divider()

    # -----------------------
    # Download CSV
    # -----------------------

    csv = table.to_csv(index=False)

    st.download_button(
        label="⬇ Download Forecast CSV",
        data=csv,
        file_name="forecast.csv",
        mime="text/csv"
    )

    st.divider()

    # -----------------------
    # Prophet Components
    # -----------------------

    st.subheader("📊 Prophet Components")

    component_fig = model.plot_components(forecast)

    st.pyplot(component_fig)

    st.divider()

    # -----------------------
    # Forecast Summary
    # -----------------------

    st.subheader("📝 Forecast Summary")

    st.success(f"""
Forecast generated successfully for the next **{hours} hours**.

Average predicted energy consumption: **{avg:.2f} MW**

Maximum predicted energy consumption: **{maximum:.2f} MW**

Minimum predicted energy consumption: **{minimum:.2f} MW**
""")

    st.divider()

    # -----------------------
    # Forecast Insights
    # -----------------------

    st.subheader("📌 Forecast Insights")

    highest = table["Predicted Energy (MW)"].max()
    lowest = table["Predicted Energy (MW)"].min()

    st.write(f"🔹 Highest predicted energy consumption: **{highest:.2f} MW**")
    st.write(f"🔹 Lowest predicted energy consumption: **{lowest:.2f} MW**")
    st.write(f"🔹 Forecast generated for **{hours} hours**.")
    st.write(
        "🔹 The Prophet model captures trends and seasonality from historical data to estimate future electricity demand."
    )

    st.divider()

    # -----------------------
    # Forecast Statistics
    # -----------------------

    st.subheader("📊 Forecast Statistics")

    st.dataframe(
        table.describe(),
        use_container_width=True
    )
    st.divider()

    st.caption(
        "Developed by Nivedita | Energy Consumption Forecasting using Facebook Prophet"
    )