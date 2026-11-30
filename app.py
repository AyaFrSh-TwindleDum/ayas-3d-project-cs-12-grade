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
        background-color: #FAF7F2;
        color: #2C241E;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .main-title {
        font-family: 'Cormorant Garamond', Georgia, serif;
        color: #3E2C23;
        font-weight: 700;
        font-size: 2.8rem;
        text-align: center;
        letter-spacing: -0.3px;
        margin-top: 8px;
        margin-bottom: 4px;
    }
    .sub-title {
        color: #7A695E;
        font-weight: 500;
        font-size: 1.02rem;
        text-align: center;
        margin-bottom: 2rem;
    }

    .result-banner {
        background-color: #FFFFFF;
        border: 1px solid #E6DDD2;
        border-top: 4px solid #C89F8A;
        border-radius: 20px;
        padding: 28px 24px;
        text-align: center;
        box-shadow: 0 10px 28px rgba(62, 44, 35, 0.06);
        margin-top: 18px;
    }
    .result-score {
        font-family: 'Cormorant Garamond', Georgia, serif;
        font-size: 4rem;
        font-weight: 700;
        color: #8C5843;
        margin: 8px 0;
        line-height: 1.1;
    }

    .game-card {
        background-color: #FFFFFF;
        border: 1px solid #EAE2D7;
        border-radius: 18px;
        padding: 22px 24px;
        margin-bottom: 16px;
        color: #2C241E;
        box-shadow: 0 6px 20px rgba(62, 44, 35, 0.04);
    }

    [data-testid="stSidebar"] {
        background-color: #F3ECE2 !important;
        border-right: 1px solid #E4DACB;
    }
    .sidebar-header {
        color: #6E4735;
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
        background-color: #F3ECE2;
        border-radius: 999px;
        padding: 8px 20px;
        color: #5C4B41;
        font-weight: 600;
        border: 1px solid #E4DACB;
    }
    .stTabs [aria-selected="true"] {
        background-color: #8C5843 !important;
        color: #FFFFFF !important;
        border-color: #8C5843 !important;
    }

    .stButton > button[kind="primary"],
    .stFormSubmitButton > button {
        background-color: #8C5843;
        color: #FFFFFF;
        border: none;
        border-radius: 12px;
        font-weight: 600;
        padding: 0.55rem 1.2rem;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button:hover {
        background-color: #734533;
        color: #FFFFFF;
    }

    p, span, label, div {
        color: #2C241E;
    }

    .footer-text {
        color: #8E7E73;
        font-size: 0.88rem;
        font-weight: 500;
        text-align: center;
        margin-top: 44px;
        padding-bottom: 16px;
    }
    </style>
""",
    unsafe_allow_html=True,
)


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
  st.title("📖 פרויקט 3: רגרסיה בשלושה מאפיינים")

  st.markdown(
      '<div class="sidebar-header">סקירת המודל</div>', unsafe_allow_html=True
  )
  st.markdown("""
    * **יעד ($y$):** דירוג ממוצע (`average_rating`)  
    * **מאפיין 1 ($x_1$):** מספר עמודים (`num_pages`)  
    * **מאפיין 2 ($x_2$):** ביקורות בטקסט (`text_reviews_count`)  
    * **מאפיין 3 ($x_3$):** סך דירוגים (`ratings_count`)
    """)

  st.divider()

  st.markdown(
      '<div class="sidebar-header">השוואת MSE מול Baseline</div>',
      unsafe_allow_html=True,
  )
  diff_pct = (
      ((model_mse - baseline_mse) / baseline_mse) * 100
      if baseline_mse
      else 0.0
  )
  c1, c2 = st.columns(2)
  c1.metric("Baseline MSE", f"{baseline_mse:.4f}")
  c2.metric("Model MSE", f"{model_mse:.4f}", delta=f"{diff_pct:.1f}%")

  st.divider()

  st.markdown(
      '<div class="sidebar-header">משוואת המודל</div>',
      unsafe_allow_html=True,
  )
  st.latex(r"\hat{y} = w_1 \tilde{x}_1 + w_2 \tilde{x}_2 + w_3 \tilde{x}_3 + b")
  st.caption(
      f"מספר ספרים בנתונים הנקיים: {total_books:,} | Bias: {bias:.3f}"
  )

st.markdown(
    '<div class="main-title">Book Rating Predictor</div>',
    unsafe_allow_html=True,
)

tab1, tab2 = st.tabs(
    ["חיזוי בלייב · Predictor", "משחק נגד המודל · Game"]
)

with tab1:
  st.markdown(
      '<div class="sub-title">הזן מספר עמודים, ביקורות וסך דירוגים לקבלת חיזוי מודל הרגרסיה</div>',
      unsafe_allow_html=True,
  )

  _, center_col, _ = st.columns([1, 2, 1])

  with center_col:
    pages_in = st.number_input(
        "מספר עמודים (num_pages - $x_1$):",
        min_value=1,
        max_value=5000,
        value=320,
        step=10,
    )
    reviews_in = st.number_input(
        "מספר ביקורות בטקסט (text_reviews_count - $x_2$):",
        min_value=0,
        max_value=500000,
        value=150,
        step=10,
    )
    ratings_in = st.number_input(
        "מספר דירוגים כולל (ratings_count - $x_3$):",
        min_value=0,
        max_value=10000000,
        value=5000,
        step=100,
    )

    pred_val = predict_rating(pages_in, reviews_in, ratings_in)

    st.markdown(
        f"""
        <div class="result-banner">
            <div style="font-size: 1.08rem; color: #3E2C23; font-weight: 600;">דירוג מנובא עבור ספר עם {pages_in} עמודים, {reviews_in:,} ביקורות ו-{ratings_in:,} דירוגים</div>
            <div class="result-score">{pred_val:.2f} <span style="font-size: 1.7rem; color: #8E7E73; font-family: 'Plus Jakarta Sans', sans-serif;">/ 5.0</span></div>
            <div style="font-size: 0.9rem; color: #7A695E; font-weight: 500;">מודל רגרסיה ליניארית לאחר נרמול • Test MSE: {model_mse:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab2:
  if "book_game_started" not in st.session_state:
    st.session_state.book_game_started = False
  if "book_round" not in st.session_state:
    st.session_state.book_round = 0
  if "book_user_pts" not in st.session_state:
    st.session_state.book_user_pts = 0
  if "book_model_pts" not in st.session_state:
    st.session_state.book_model_pts = 0
  if "book_history" not in st.session_state:
    st.session_state.book_history = []

  def reset_book_game():
    st.session_state.book_game_started = True
    st.session_state.book_round = 0
    st.session_state.book_user_pts = 0
    st.session_state.book_model_pts = 0
    st.session_state.book_history = []

  if not st.session_state.book_game_started:
    st.markdown(
        "<h3 style='text-align: center; color: #3E2C23;'>נצח את המודל · Beat the Model</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="game-card">
        <h4 style="color: #8C5843; margin-top: 0;">חוקי המשחק:</h4>
        <ol style="color: #2C241E; font-size: 1rem; line-height: 1.85; margin-bottom: 0;">
            <li>המשחק כולל <b>5 סיבובים</b>, ובכל סיבוב תוצג דוגמה של ספר אמיתי מהדאטה-סט.</li>
            <li>המשימה שלך היא לנחש את הדירוג הממוצע האמיתי של הספר על סמך מספר העמודים, הביקורות וסך הדירוגים.</li>
            <li>המודל ייתן חיזוי משלו במקביל!</li>
            <li><b>שיטת הניקוד:</b> מי שהערך שלו קרוב יותר לציון האמיתי יקבל <b>100 נקודות</b> בסיבוב. במקרה של שוויון, שניכם תזכו בנקודות!</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    st.button(
        "התחל משחק חדש",
        on_click=reset_book_game,
        use_container_width=True,
        type="primary",
    )

  elif st.session_state.book_round >= len(game_dataset):
    st.balloons()
    st.markdown(
        "<h3 style='text-align: center; color: #3E2C23;'>המשחק הסתיים!</h3>",
        unsafe_allow_html=True,
    )

    col_u, col_m = st.columns(2)
    col_u.metric("הניקוד שלך", f"{st.session_state.book_user_pts} נק'")
    col_m.metric("הניקוד של המודל", f"{st.session_state.book_model_pts} נק'")

    if st.session_state.book_user_pts > st.session_state.book_model_pts:
      st.success("כל הכבוד! ניצחת את המודל!")
    elif st.session_state.book_user_pts < st.session_state.book_model_pts:
      st.error("המודל ניצח הפעם! נסי שוב.")
    else:
      st.info("תיקו! ביצועים מרשימים לשני הצדדים.")

    st.markdown("### סיכום הסיבובים:")
    history_df = pd.DataFrame(st.session_state.book_history)
    st.dataframe(history_df, use_container_width=True)

    st.button(
        "שחק שוב", on_click=reset_book_game, use_container_width=True
    )

  else:
    book = game_dataset[st.session_state.book_round]

    st.markdown(
        f"<h3 style='color: #3E2C23;'>סיבוב {st.session_state.book_round + 1} מתוך {len(game_dataset)}</h3>",
        unsafe_allow_html=True,
    )

    st.progress((st.session_state.book_round) / len(game_dataset))

    score_c1, score_c2 = st.columns(2)
    score_c1.metric("ניקוד משתמש", st.session_state.book_user_pts)
    score_c2.metric("ניקוד מודל", st.session_state.book_model_pts)

    st.markdown(
        f"""
        <div class="game-card">
            <h2 style="color: #8C5843; margin-top: 0;">הספר: {book['title']}</h2>
            <p style="font-size: 1.05rem; color: #2C241E;"><b>מספר עמודים:</b> {book['pages']}</p>
            <p style="font-size: 1.05rem; color: #2C241E;"><b>ביקורות בטקסט:</b> {book['reviews']:,}</p>
            <p style="font-size: 1.05rem; color: #2C241E; margin-bottom: 0;"><b>סך דירוגים:</b> {book['ratings']:,}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form(key=f"book_round_{st.session_state.book_round}"):
      guess = st.slider(
          "מה לדעתך הדירוג הממוצע האמיתי של הספר?",
          min_value=1.0,
          max_value=5.0,
          value=4.0,
          step=0.05,
      )
      submitted = st.form_submit_button("הגש ניחוש")

    if submitted:
      m_pred = predict_rating(book["pages"], book["reviews"], book["ratings"])
      real_r = book["real_rating"]

      u_err = abs(guess - real_r)
      m_err = abs(m_pred - real_r)

      if u_err < m_err:
        st.session_state.book_user_pts += 100
        winner = "המשתמש"
      elif m_err < u_err:
        st.session_state.book_model_pts += 100
        winner = "המודל"
      else:
        st.session_state.book_user_pts += 100
        st.session_state.book_model_pts += 100
        winner = "תיקו"

      st.session_state.book_history.append({
          "ספר": book["title"],
          "דירוג אמיתי": real_r,
          "ניחוש משתמש": guess,
          "חיזוי מודל": m_pred,
          "מנצח הסיבוב": winner,
      })

      st.info(
          f"**הדירוג האמיתי:** {real_r} | **חיזוי המודל:** {m_pred} | **הניחוש שלך:** {guess}"
      )

      st.session_state.book_round += 1
      st.button("לסיבוב הבא")

st.markdown(
    '<div class="footer-text">פרויקט 3 · רגרסיה ליניארית · Streamlit</div>',
    unsafe_allow_html=True,
)
