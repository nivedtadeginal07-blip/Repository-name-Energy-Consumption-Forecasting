import streamlit as st
import plotly.express as px
from utils.data_loader import load_data

# Load Dataset
df = load_data()

st.set_page_config(layout="wide")

# -----------------------------
# Header
# -----------------------------

st.title("⚡ Energy Consumption Forecasting")

st.markdown("""
### Predict Future Electricity Demand using Machine Learning

This dashboard forecasts hourly electricity consumption using the **Facebook Prophet** model.
""")

st.divider()

# -----------------------------
# KPI Cards
# -----------------------------

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("📊 Total Records", f"{len(df):,}")

with col2:
    st.metric("🤖 Model", "Prophet")

with col3:
    st.metric("⚡ Data Frequency", "Hourly")

with col4:
    st.metric(
        "📅 Dataset Years",
        f"{df['Datetime'].dt.year.min()} - {df['Datetime'].dt.year.max()}"
    )

st.divider()

# -----------------------------
# Energy Trend
# -----------------------------

st.subheader("📈 Historical Energy Consumption")

fig = px.line(
    df.head(1000),
    x="Datetime",
    y="DUQ_MW",
    title="Energy Consumption Trend"
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Bottom Cards
# -----------------------------

left, right = st.columns(2)

with left:
    st.success("""
### 🎯 Project Goal

Predict future electricity demand using historical data.

Generate accurate forecasts that help understand future consumption trends.
""")

with right:
    st.info("""
### 🛠 Technology Stack

• Python

• Streamlit

• Pandas

• Plotly

• Facebook Prophet

• Scikit-learn
""")
    st.divider()

    st.caption(
        "Developed by Nivedita | Energy Consumption Forecasting using Facebook Prophet"
    )