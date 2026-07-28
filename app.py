import streamlit as st

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AI Model Arena Rank Predictor",
    page_icon="🏆",
    layout="centered"
)

# --- 1. SAFE DEPENDENCY IMPORTS ---
DEPENDENCIES_LOADED = True
IMPORT_ERROR_MSG = ""

try:
    import numpy as np
    import pandas as pd
    import joblib
except ImportError as e:
    DEPENDENCIES_LOADED = False
    IMPORT_ERROR_MSG = str(e)

# --- CUSTOM UI STYLING ---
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

# Render main header regardless of errors
st.markdown("<h1 class='main-title'>🏆 AI Model Arena Rank Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Predict Model Leaderboard Ranks using Rating, Variance, Vote Count & Year</p>", unsafe_allow_html=True)

# Check for dependency error right under header
if not DEPENDENCIES_LOADED:
    st.error(f"⚠️ **Missing Dependencies Detected:** {IMPORT_ERROR_MSG}")
    st.info("💡 Please install missing Python libraries in your environment:\n\n```bash\npip install joblib scikit-learn numpy pandas streamlit\n```")

# --- 2. SAFE ASSET LOADING FUNCTION ---
@st.cache_resource
def load_all_assets():
    assets = {
        'model': None,
        'scaler': None,
        'columns': None,
        'errors': []
    }
    
    if not DEPENDENCIES_LOADED:
        return assets

    # Safe loading for ML_model.pkl
    try:
        assets['model'] = joblib.load('ML_model.pkl')
    except Exception as e:
        assets['errors'].append(f"Failed to load 'ML_model.pkl': {str(e)}")

    # Safe loading for scaler.pkl
    try:
        assets['scaler'] = joblib.load('scaler.pkl')
    except Exception as e:
        assets['errors'].append(f"Failed to load 'scaler.pkl': {str(e)}")

    # Safe loading for columns.pkl
    try:
        assets['columns'] = joblib.load('columns.pkl')
    except Exception as e:
        assets['errors'].append(f"Failed to load 'columns.pkl': {str(e)}")

    return assets

assets = load_all_assets()

# Display Model Status Banners
st.markdown("---")
if DEPENDENCIES_LOADED:
    if assets['model'] is not None and assets['scaler'] is not None:
        st.success("🚀 **System Ready:** Machine Learning model and scaler files loaded successfully.")
    else:
        st.warning("⚠️ **Partial Assets Warning:** Some required model files are missing or corrupted.")
        for err in assets['errors']:
            st.caption(f"• {err}")

# --- 3. INPUT FORM (UI Always Renders) ---
st.markdown("### 📊 Enter Numerical Model Metrics")

with st.form("rank_prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        rating = st.number_input(
            "Rating (`rating`)",
            min_value=0.0,
            max_value=3000.0,
            value=1094.0,
            step=10.0,
            help="Current Elo/Performance Rating of the AI Model"
        )
        
        variance = st.number_input(
            "Variance (`variance`)",
            min_value=0.0,
            max_value=100.0,
            value=10.444272,
            format="%.6f",
            help="Statistical variance score"
        )

    with col2:
        vote_count = st.number_input(
            "Vote Count (`vote_count`)",
            min_value=0.0,
            max_value=500000.0,
            value=12857.0,
            step=100.0,
            help="Total votes cast for the model"
        )
        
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

# --- 4. PREDICTION INFERENCE LOGIC ---
if submit_btn:
    if not DEPENDENCIES_LOADED:
        st.error("❌ Cannot execute prediction: Required packages (numpy, pandas, joblib) are not installed.")
    elif assets['model'] is None or assets['scaler'] is None:
        st.error("❌ Cannot execute prediction: Model or Scaler files (`ML_model.pkl` / `scaler.pkl`) are missing from the directory.")
    else:
        try:
            # 1. First 3 features that the StandardScaler expects
            num_features_3 = np.array([[rating, variance, vote_count]])
            
            # 2. Scale the 3 numerical features
            scaled_3_features = assets['scaler'].transform(num_features_3)
            
            # 3. Try predicting: First with all 4 features, and fallback to 3 features if model expects 3
            try:
                # Combine scaled 3 features with the raw 'year' feature
                input_data_4 = np.hstack((scaled_3_features, [[year]]))
                predicted_rank = assets['model'].predict(input_data_4)[0]
            except Exception:
                # If model itself was also trained on only 3 features
                predicted_rank = assets['model'].predict(scaled_3_features)[0]
            
            # Display Prediction Card
            st.markdown("---")
            st.markdown("### 🏆 Prediction Result")
            
            rank_display = max(1, int(round(float(predicted_rank))))
            
            res_c1, res_c2 = st.columns(2)
            with res_c1:
                st.metric(label="Estimated Leaderboard Rank", value=f"#{rank_display}")
            with res_c2:
                st.metric(label="Raw Prediction Score", value=f"{float(predicted_rank):.4f}")
                
            st.info(f"💡 Based on metrics **(Rating: {rating}, Variance: {variance:.2f}, Votes: {vote_count:.0f}, Year: {year})**, the estimated rank is **#{rank_display}**.")
            
        except Exception as prediction_error:
            st.error(f"❌ An error occurred during prediction inference: {str(prediction_error)}")
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #888888; font-size: 13px;'>AI Model Arena Rank Predictor | Robust Fault-Tolerant System</p>", unsafe_allow_html=True)