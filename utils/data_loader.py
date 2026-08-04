import streamlit as st
import pandas as pd

@st.cache_data
def load_data():
    df = pd.read_csv("data/DUQ_hourly.csv")
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    return df