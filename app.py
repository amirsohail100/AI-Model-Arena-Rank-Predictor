import streamlit as st
import numpy as np
import pandas as pd
import joblib

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Model Arena Rank Predictor",
    page_icon="🏆",
    layout="centered"
)

# --- CUSTOM STYLING ---
st.markdown("""
    <style>
    .main-title {
        font-family: 'Inter', sans-serif;
        color: #1E293B;
        font-weight: 800;
        text-align: center;
        margin-bottom: 5px;
    }
    .subtitle {
        color: #64748B;
        text-align: center;
        font-size: 16px;
        margin-bottom: 25px;
    }
    .stButton>button {
        border-radius: 8px;
        height: 48px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-title'>🏆 AI Model Arena Rank Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Predict Model Leaderboard Ranks using Rating, Variance, Vote Count & Year</p>", unsafe_allow_html=True)

# --- LOAD PICKLE ASSETS VIA JOBLIB ---
@st.cache_resource
def load_assets():
    assets = {}
    try:
        assets['model'] = joblib.load('ML_model.pkl')
        assets['scaler'] = joblib.load('scaler.pkl')
        assets['columns'] = joblib.load('columns.pkl')
    except Exception as e:
        st.error(f"Error loading model assets: {e}")
    return assets

assets = load_assets()

# --- STATUS BAR ---
if assets.get('model') is not None and assets.get('scaler') is not None:
    st.success("🚀 **System Ready:** `ML_model.pkl` and `scaler.pkl` loaded successfully via joblib!")
else:
    st.warning("⚠️ Could not load pickle files. Please verify directory structure.")

st.markdown("---")

# --- NUMERICAL FEATURE INPUTS SECTION ---
st.markdown("### 📊 Enter Numerical Model Metrics")

# Form for user inputs
with st.form("rank_prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        # Rating input box & slider
        rating = st.number_input(
            "Rating (`rating`)",
            min_value=0.0,
            max_value=3000.0,
            value=1094.0,
            step=10.0,
            help="Current Elo/Performance Rating of the AI Model"
        )
        
        # Variance input box
        variance = st.number_input(
            "Variance (`variance`)",
            min_value=0.0,
            max_value=100.0,
            value=10.444272,
            format="%.6f",
            help="Statistical variance score"
        )

    with col2:
        # Vote count input box
        vote_count = st.number_input(
            "Vote Count (`vote_count`)",
            min_value=0.0,
            max_value=500000.0,
            value=12857.0,
            step=100.0,
            help="Total votes cast for the model"
        )
        
        # Year selection box / slider
        year = st.slider(
            "Evaluation Year (`year`)",
            min_value=2020,
            max_value=2026,
            value=2023,
            step=1,
            help="Year when the model was evaluated"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    submit_btn = st.form_submit_button("🎯 Predict Model Rank", type="primary", use_container_width=True)

# --- INFERENCE & PREDICTION ---
if submit_btn:
    if assets.get('model') is not None and assets.get('scaler') is not None:
        try:
            # Prepare input array (rating, variance, vote_count, year)
            input_data = np.array([[rating, variance, vote_count, year]])
            
            # Apply feature scaling
            scaled_data = assets['scaler'].transform(input_data)
            
            # Predict rank
            predicted_rank = assets['model'].predict(scaled_data)[0]
            
            # Display result card
            st.markdown("---")
            st.markdown("### 🏆 Prediction Result")
            
            rank_display = max(1, int(round(float(predicted_rank))))
            
            res_c1, res_c2 = st.columns(2)
            with res_c1:
                st.metric(label="Estimated Leaderboard Rank", value=f"#{rank_display}")
            with res_c2:
                st.metric(label="Raw Prediction Score", value=f"{float(predicted_rank):.4f}")
                
            st.info(f"💡 Based on metrics **(Rating: {rating}, Variance: {variance:.2f}, Votes: {vote_count:.0f}, Year: {year})**, the model is estimated to hold **Rank #{rank_display}**.")
            
        except Exception as e:
            st.error(f"Prediction failed: {e}")
    else:
        st.error("Model or Scaler not loaded. Please check your `.pkl` files.")

st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888888; font-size: 13px;'>AI Model Arena Rank Predictor | Numerical ML Pipeline</p>", unsafe_allow_html=True)