import streamlit as st
import pandas as pd
import plotly.express as px

from prophet import Prophet
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from utils.data_loader import load_data

# -------------------------
# Load Dataset
# -------------------------

df = load_data()

df = df.rename(
    columns={
        "Datetime": "ds",
        "DUQ_MW": "y"
    }
)

df["ds"] = pd.to_datetime(df["ds"])

# -------------------------
# Train Model
# -------------------------

model = Prophet()

model.fit(df)

forecast = model.predict(df[["ds"]])

actual = df["y"]
predicted = forecast["yhat"]

# -------------------------
# Calculate Metrics
# -------------------------

mae = mean_absolute_error(actual, predicted)
rmse = mean_squared_error(actual, predicted) ** 0.5
r2 = r2_score(actual, predicted)

# -------------------------
# Page Title
# -------------------------

st.title("📉 Model Performance")

st.markdown("""
Evaluate the forecasting model using standard Machine Learning evaluation metrics.
""")

st.divider()

# -------------------------
# Metrics
# -------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MAE", f"{mae:.2f}")

with col2:
    st.metric("RMSE", f"{rmse:.2f}")

with col3:
    st.metric("R² Score", f"{r2:.4f}")

st.divider()

# -------------------------
# Actual vs Predicted
# -------------------------

st.subheader("📈 Actual vs Predicted")

comparison = pd.DataFrame({
    "Date": df["ds"],
    "Actual": actual,
    "Predicted": predicted
})

fig = px.line(
    comparison.head(1000),
    x="Date",
    y=["Actual", "Predicted"],
    title="Actual vs Predicted Energy Consumption"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# -------------------------
# Residual Errors
# -------------------------

comparison["Residual"] = comparison["Actual"] - comparison["Predicted"]

st.subheader("📊 Residual Error Distribution")

fig = px.histogram(
    comparison,
    x="Residual",
    nbins=40,
    title="Residual Error Histogram"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# -------------------------
# Sample Predictions
# -------------------------

st.subheader("📋 Prediction Sample")

st.dataframe(
    comparison.head(20),
    use_container_width=True
)

st.divider()

# -------------------------
# Performance Summary
# -------------------------

st.subheader("📝 Model Summary")

st.success(f"""
✅ Mean Absolute Error : {mae:.2f}

✅ Root Mean Squared Error : {rmse:.2f}

✅ R² Score : {r2:.4f}

The Prophet model successfully captures the historical trend and seasonal patterns of the DUQ hourly energy consumption dataset.
""")
st.divider()

st.caption(
    "Developed by Nivedita | Energy Consumption Forecasting using Facebook Prophet"
)