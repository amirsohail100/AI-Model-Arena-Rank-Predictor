# 🏆 AI Model Arena Rank Predictor

An interactive **Machine Learning Web Application** built with **Streamlit** to predict the leaderboard rank of AI models based on key numerical performance metrics.

---

## 📌 Project Overview

The **AI Model Arena Rank Predictor** utilizes a trained Machine Learning model (`ML_model.pkl`) and a feature scaling pipeline (`scaler.pkl`) to estimate model leaderboard rankings.

By inputting key parameters such as **Rating**, **Variance**, **Vote Count**, and **Evaluation Year**, the application processes the features through a standardized pipeline to output an accurate predicted rank.

---

## 🛠️ Tech Stack & Dependencies

- **Frontend / UI:** [Streamlit](https://streamlit.io/)
- **Language:** Python 3.8+
- **Machine Learning:** [Scikit-Learn](https://scikit-learn.org/)
- **Data Processing:** [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
- **Model Serialization:** [Joblib](https://joblib.readthedocs.io/)

---

## 📁 Repository Structure

```text
├── app.py                      # Main Streamlit Web Application
├── ML_model.pkl                # Pre-trained Machine Learning Model
├── scaler.pkl                  # Fitted StandardScaler Object
├── columns.pkl                 # Feature Column Definitions
├── requirements.txt            # Python Dependencies List
└── README.md                   # Project Documentation



AI Model Arena Rank Predictor is a Streamlit web application designed to forecast model ranks based on ratings, variance, vote counts, year, and text descriptions. Built with Python, Scikit-Learn, Keras, and Joblib, it provides seamless real-time predictions using pickled scalers, tokenizers, and ML/DL models.
```
