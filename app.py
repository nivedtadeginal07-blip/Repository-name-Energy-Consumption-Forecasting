import streamlit as st

st.set_page_config(
    page_title="Energy Consumption Forecasting",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------
# Sidebar
# -----------------------

st.sidebar.image("assets/logo.png", width=120)

st.sidebar.title("⚡ Energy Forecasting")

st.sidebar.markdown("""
### Machine Learning Project

Predict future electricity demand using the **Facebook Prophet** algorithm.

---

### 📌 Pages

🏠 Dashboard

📊 Dataset Analysis

📈 Forecast

📉 Model Performance

ℹ About
""")

st.sidebar.info("""
Developer:
Nivedita

B.Tech 3rd Year
""")

# -----------------------
# Home Page
# -----------------------

st.title("⚡ Energy Consumption Forecasting")

st.markdown("""
### ⚡ Project Overview

This dashboard predicts future electricity demand using historical hourly
energy consumption data from the DUQ dataset.

The application uses the **Facebook Prophet** machine learning algorithm
to identify trends, seasonality, and future energy demand.

### ✨ Features

- 📈 Interactive Energy Consumption Dashboard
- 🤖 Machine Learning Forecasting
- 📊 Dataset Analysis
- 📉 Model Performance Evaluation
- 📥 Download Forecast Results
""")