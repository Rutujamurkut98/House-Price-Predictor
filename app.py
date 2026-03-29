"""Simple Streamlit UI for house price prediction."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).parent
MODELS_DIR = ROOT / "models"


st.set_page_config(
  page_title="House Price Predictor",
  page_icon="🏠",
  layout="centered",
)


@st.cache_resource
def load_model():
  return joblib.load(MODELS_DIR / "pipeline.joblib")


@st.cache_data
def load_metrics():
  with open(MODELS_DIR / "metrics.json") as f:
    return json.load(f)


@st.cache_data
def load_feature_names():
  return (MODELS_DIR / "feature_names.txt").read_text().strip().split("\n")


pipeline = load_model()
metrics = load_metrics()
feature_names = load_feature_names()


st.markdown(
  """
  <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;700;800&display=swap');

    html, body, [class*="css"] {
      font-family: 'Outfit', sans-serif;
    }

    .stApp {
      background:
        radial-gradient(circle at 10% 10%, rgba(255, 183, 3, 0.18), transparent 35%),
        radial-gradient(circle at 90% 20%, rgba(142, 202, 230, 0.28), transparent 32%),
        linear-gradient(180deg, #f7fbff 0%, #eef6ff 100%);
    }

    .hero-wrap {
      text-align: center;
      padding: 0.4rem 0 1.2rem;
      animation: fadeIn 550ms ease-out;
    }

    .hero-title {
      font-size: 2.15rem;
      font-weight: 800;
      color: #102a43;
      margin-bottom: 0.2rem;
      letter-spacing: 0.01em;
    }

    .hero-sub {
      color: #486581;
      font-size: 1rem;
      margin-bottom: 0;
    }

    .section-card {
      background: rgba(255, 255, 255, 0.78);
      border: 1px solid rgba(16, 42, 67, 0.08);
      border-radius: 16px;
      padding: 1rem 1rem 0.2rem;
      backdrop-filter: blur(8px);
      box-shadow: 0 12px 30px rgba(16, 42, 67, 0.08);
      animation: fadeIn 650ms ease-out;
    }

    .result-card {
      margin-top: 0.75rem;
      background: linear-gradient(135deg, #0b7285 0%, #1d4ed8 100%);
      border-radius: 16px;
      color: #ffffff;
      padding: 1.1rem 1rem;
      text-align: center;
      box-shadow: 0 16px 30px rgba(29, 78, 216, 0.28);
      animation: riseIn 450ms ease-out;
    }

    .result-label {
      text-transform: uppercase;
      font-size: 0.78rem;
      letter-spacing: 0.09em;
      opacity: 0.92;
      margin-bottom: 0.35rem;
    }

    .result-price {
      font-size: 2rem;
      font-weight: 800;
      line-height: 1.15;
      margin-bottom: 0.35rem;
    }

    .result-range {
      font-size: 0.92rem;
      opacity: 0.95;
    }

    .stButton > button {
      border-radius: 999px;
      font-weight: 700;
      font-size: 1rem;
      padding: 0.55rem 1.4rem;
      border: none;
      background: linear-gradient(90deg, #0ea5a4 0%, #2563eb 100%);
      color: white;
      transition: transform 0.2s ease, box-shadow 0.2s ease;
      box-shadow: 0 8px 20px rgba(37, 99, 235, 0.26);
    }

    .stButton > button:hover {
      transform: translateY(-1px) scale(1.01);
      box-shadow: 0 12px 22px rgba(37, 99, 235, 0.3);
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(6px); }
      to { opacity: 1; transform: translateY(0); }
    }

    @keyframes riseIn {
      from { opacity: 0; transform: translateY(10px); }
      to { opacity: 1; transform: translateY(0); }
    }
  </style>
  """,
  unsafe_allow_html=True,
)


st.markdown(
  """
  <div class="hero-wrap">
    <div class="hero-title">House Price Predictor</div>
    <p class="hero-sub">Simple, clean prediction experience in US Dollars.</p>
  </div>
  """,
  unsafe_allow_html=True,
)


st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("Input Details")

col1, col2 = st.columns(2)
with col1:
  med_inc = st.slider("Median income ($10k units)", 0.5, 15.0, 5.0, 0.1)
  house_age = st.slider("House age (years)", 1, 52, 20, 1)
  ave_rooms = st.slider("Average rooms", 1, 12, 5, 1)
  ave_bedrms = st.slider("Average bedrooms", 1, 6, 2, 1)

with col2:
  population = st.slider("Block group population", 5, 10000, 1200, 10)
  ave_occup = st.slider("Average occupancy", 1.0, 10.0, 3.0, 0.1)
  latitude = st.slider("Latitude", 32.5, 42.0, 37.0, 0.1)
  longitude = st.slider("Longitude", -124.5, -114.3, -119.0, 0.1)


rooms_per_household = ave_rooms / max(house_age, 1) * 10
bedrooms_per_room = ave_bedrms / max(ave_rooms, 1)
population_per_house = population / max(ave_occup, 1)

input_df = pd.DataFrame([
  {
    "MedInc": med_inc,
    "HouseAge": house_age,
    "AveRooms": ave_rooms,
    "AveBedrms": ave_bedrms,
    "Population": population,
    "AveOccup": ave_occup,
    "Latitude": latitude,
    "Longitude": longitude,
    "rooms_per_household": rooms_per_household,
    "bedrooms_per_room": bedrooms_per_room,
    "population_per_house": population_per_house,
  }
])[feature_names]


st.subheader("Prediction")

btn_col_left, btn_col_mid, btn_col_right = st.columns([1, 2, 1])
with btn_col_mid:
  do_predict = st.button("Predict House Price", type="primary", use_container_width=True)

if do_predict:
  predicted_price_usd = float(pipeline.predict(input_df)[0])
  ci_margin_usd = metrics["mae"] * 1.5
  low_price_usd = max(50_000, predicted_price_usd - ci_margin_usd)
  high_price_usd = predicted_price_usd + ci_margin_usd

  st.session_state["prediction_result"] = {
    "price_usd": predicted_price_usd,
    "low_usd": low_price_usd,
    "high_usd": high_price_usd,
  }

if "prediction_result" in st.session_state:
  result = st.session_state["prediction_result"]
  st.markdown(
    f"""
    <div class="result-card">
      <div class="result-label">Estimated House Price</div>
      <div class="result-price">$ {result['price_usd']:,.0f}</div>
      <div class="result-range">Approximate range: $ {result['low_usd']:,.0f} to $ {result['high_usd']:,.0f}</div>
    </div>
    """,
    unsafe_allow_html=True,
  )
else:
  st.info("Set the inputs and click 'Predict House Price' to see the result.")

st.markdown('</div>', unsafe_allow_html=True)
