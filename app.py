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

st.markdown("""
    <style>
    .stApp {
        background-color: #FCF9F7;
        color: #4A3224;
        font-family: sans-serif;
    }

    .main-title {
        color: #7D4B30;
        font-weight: 700;
        font-size: 2.8rem;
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
        background-color: #FFFFFF;
        border: 1.5px solid #E8C5CE;
        border-top: 4px solid #A46B4B;
        border-radius: 20px;
        padding: 28px 24px;
        text-align: center;
        box-shadow: 0 10px 26px rgba(125, 75, 48, 0.07);
        margin-top: 18px;
    }
    .result-score {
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
        background-color: #F8EEF0;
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
        background-color: #D88A9E;
        color: #FFFFFF;
        border-color: #D88A9E;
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
        background-color: #B56378;
        color: #FFFFFF;
    }

    p, span, label, div {
        color: #4A3224;
    }

    .footer-text {
        color: #9B7E6E;
        font-size: 0.88rem;
        font-weight: 500;
        text-align: center;
        margin-top: 44px;
        padding-bottom: 16px;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data
def load_clean_books():
  csv_path = "books_data.csv" if os.path.exists("books_data.csv") else "books.csv"
  df = pd.read_csv(csv_path, on_bad_lines="skip")
  df.columns = df.columns.str.strip()

  feature_cols = ["num_pages", "text_reviews_count", "ratings_count"]
  target_col = "average_rating"

  for col in feature_cols + [target_col]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

  clean_df = df.dropna(subset=feature_cols + [target_col]).copy()
  clean_df = clean_df[
      (clean_df["num_pages"] > 0)
      & (clean_df["average_rating"] >= 1.0)
      & (clean_df["average_rating"] <= 5.0)
  ]
  return clean_df, feature_cols, target_col


@st.cache_resource
def train_model_from_data():
  clean_df, feature_cols, target_col = load_clean_books()

  X = clean_df[feature_cols].to_numpy(dtype=float)
  y = clean_df[target_col].to_numpy(dtype=float)

  rng = np.random.default_rng(42)
  indices = rng.permutation(len(X))
  split_idx = int(len(X) * 0.8)
  train_idx, test_idx = indices[:split_idx], indices[split_idx:]

  X_train, X_test = X[train_idx], X[test_idx]
  y_train, y_test = y[train_idx], y[test_idx]

  baseline_mean = float(np.mean(y_train))
  baseline_pred_test = np.full_like(y_test, fill_value=baseline_mean, dtype=float)
  baseline_mse = float(np.mean((y_test - baseline_pred_test) ** 2))

  mean_vals = np.mean(X_train, axis=0)
  std_vals = np.std(X_train, axis=0)
  std_vals = np.where(std_vals == 0, 1.0, std_vals)

  X_train_scaled = (X_train - mean_vals) / std_vals
  X_test_scaled = (X_test - mean_vals) / std_vals

  A_train = np.column_stack([X_train_scaled, np.ones(len(X_train_scaled))])
  params, _, _, _ = np.linalg.lstsq(A_train, y_train, rcond=None)
  weights = params[:-1]
  bias = float(params[-1])

  y_pred_test = X_test_scaled @ weights + bias
  model_mse = float(np.mean((y_test - y_pred_test) ** 2))

  sample_df = clean_df.sample(n=min(5, len(clean_df)), random_state=42)
  game_books = []
  title_col = "title" if "title" in sample_df.columns else None
  for idx, row in sample_df.iterrows():
    book_title = str(row[title_col])[:45] if title_col else f"ספר #{int(idx)}"
    game_books.append({
        "title": book_title,
        "pages": int(row["num_pages"]),
        "reviews": int(row["text_reviews_count"]),
        "ratings": int(row["ratings_count"]),
        "real_rating": round(float(row[target_col]), 2),
    })

  return weights, bias, mean_vals, std_vals, baseline_mse, model_mse, len(clean_df), game_books


with st.spinner("טוען נתוני ספרים ומאמן את המודל..."):
  weights, bias, mean_vals, std_vals, baseline_mse, model_mse, total_books, game_dataset = (
      train_model_from_data()
  )


def predict_rating(pages, reviews, ratings):
  x_in = np.array([pages, reviews, ratings], dtype=float)
  x_scaled = (x_in - mean_vals) / std_vals
  pred = float(x_scaled @ weights + bias)
  return round(float(np.clip(pred, 1.0, 5.0)), 2)


with st.sidebar:
  st.title("
