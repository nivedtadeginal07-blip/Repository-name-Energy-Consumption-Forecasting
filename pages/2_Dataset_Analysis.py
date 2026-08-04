import streamlit as st
import pandas as pd
import plotly.express as px

from utils.data_loader import load_data

# -----------------------
# Load Dataset
# -----------------------

df = load_data()

df["Datetime"] = pd.to_datetime(df["Datetime"])

# -----------------------
# Title
# -----------------------

st.title("📊 Dataset Analysis")

st.markdown("""
Explore the historical energy consumption dataset using interactive charts and statistics.
""")

st.divider()

# -----------------------
# Dataset Overview
# -----------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("📊 Records", f"{len(df):,}")

with col2:
    st.metric("📋 Columns", len(df.columns))

with col3:
    st.metric("❌ Missing Values", df.isnull().sum().sum())

st.divider()

# -----------------------
# Preview Dataset
# -----------------------

st.subheader("📋 Dataset Preview")

st.dataframe(
    df.head(20),
    use_container_width=True
)

st.divider()

# -----------------------
# Statistical Summary
# -----------------------

st.subheader("📈 Statistical Summary")

st.dataframe(
    df.describe(),
    use_container_width=True
)

st.divider()

# -----------------------
# Energy Consumption Trend
# -----------------------

st.subheader("⚡ Energy Consumption Trend")

fig = px.line(
    df.head(1000),
    x="Datetime",
    y="DUQ_MW",
    title="Hourly Energy Consumption"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# -----------------------
# Monthly Average Consumption
# -----------------------

st.subheader("📅 Monthly Average Consumption")

monthly = df.copy()

monthly["Month"] = monthly["Datetime"].dt.month_name()

monthly_avg = (
    monthly.groupby("Month")["DUQ_MW"]
    .mean()
    .reset_index()
)

fig = px.bar(
    monthly_avg,
    x="Month",
    y="DUQ_MW",
    title="Average Monthly Energy Consumption"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# -----------------------
# Distribution
# -----------------------

st.subheader("📊 Energy Distribution")

fig = px.histogram(
    df,
    x="DUQ_MW",
    nbins=40,
    title="Distribution of Energy Consumption"
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.divider()

# -----------------------
# Correlation
# -----------------------

st.subheader("📌 Dataset Information")

st.info(f"""
Dataset Name: DUQ Hourly Energy Consumption

Total Records: {len(df):,}

Time Span:
{df['Datetime'].min().date()} to {df['Datetime'].max().date()}

Machine Learning Model:
Facebook Prophet
""")
st.divider()

st.caption(
    "Developed by Nivedita | Energy Consumption Forecasting using Facebook Prophet"
)