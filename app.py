import os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Book Rating Predictor & Game",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,600;0,700;1,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    .stApp {
        background-color: #FCF9F7;
        color: #4A3224;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .main-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        color: #7D4B30;
        font-weight: 700;
        font-size: 2.85rem;
        text-align: center;
        letter-spacing: -0.3px;
        margin-top: 8px;
        margin-bottom: 4px;
    }
    .sub-title {
        color: #8A6956;
        font-weight: 500;
        font-size: 1.02rem;
        text-align: center;
        margin-bottom: 2rem;
    }

    .result-banner {
        background: linear-gradient(180deg, #FFFFFF 0%, #FDF4F6 100%);
        border: 1.5px solid #E8C5CE;
        border-top: 4px solid #A46B4B;
        border-radius: 20px;
        padding: 28px 24px;
        text-align: center;
        box-shadow: 0 10px 26px rgba(125, 75, 48, 0.07);
        margin-top: 18px;
    }
    .result-score {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 4rem;
        font-weight: 700;
        color: #B56378;
        margin: 8px 0;
        line-height: 1.1;
    }

    .game-card {
        background-color: #FFFFFF;
        border: 1.5px solid #EAD8CA;
        border-radius: 18px;
        padding: 22px 24px;
        margin-bottom: 16px;
        color: #4A3224;
        box-shadow: 0 6px 20px rgba(125, 75, 48, 0.05);
    }

    [data-testid="stSidebar"] {
        background-color: #F8EEF0 !important;
        border-right: 1.5px solid #E7D4D8;
    }
    .sidebar-header {
        color: #8C583A;
        font-size: 0.92rem;
        font-weight: 700;
        letter-spacing: 0.4px;
        text-transform: uppercase;
        margin-top: 14px;
        margin-bottom: 8px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        justify-content: center;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #FFFFFF;
        border-radius: 999px;
        padding: 8px 20px;
        color: #7D4B30;
        font-weight: 600;
        border: 1.5px solid #E6D3C6;
    }
    .stTabs [aria-selected="true"] {
        background-color: #D88A9E !important;
        color: #FFFFFF !important;
        border-color: #D88A9E !important;
    }

    .stButton > button[kind="primary"],
    .stFormSubmitButton > button {
        background-color: #9C6344;
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {
        background-color: #B5637
