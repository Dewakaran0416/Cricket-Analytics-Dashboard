# 🏏 Elite Cricket Analytics Engine

## 🚀 Overview

Elite Cricket Analytics Engine is a real-time cricket match analytics platform built using Machine Learning, FastAPI, and Streamlit.

The project predicts live match win probability using ball-by-ball IPL cricket data and provides interactive analytics dashboards for player performance, venue analysis, and match insights.

---

# 🔥 Features

✅ Real-time win probability prediction
✅ Ball-by-ball feature engineering
✅ XGBoost Machine Learning model
✅ Interactive Streamlit dashboard
✅ FastAPI backend API
✅ Venue-based analytics
✅ Player impact scoring system
✅ Data visualization using Plotly & Matplotlib

---

# 🧠 Tech Stack

| Technology   | Usage               |
| ------------ | ------------------- |
| Python       | Core Development    |
| Pandas       | Data Processing     |
| XGBoost      | Machine Learning    |
| Scikit-learn | Model Evaluation    |
| Streamlit    | Dashboard UI        |
| FastAPI      | Backend API         |
| Plotly       | Interactive Charts  |
| Joblib       | Model Serialization |

---

# 📂 Project Structure

```text
cricket-analytics/
│
├── data/
│   ├── matches.csv
│   └── deliveries.csv
│
├── models/
│   └── live_win_model.pkl
│
├── cricket_analysis.ipynb
├── app.py
├── api.py
├── requirements.txt
└── README.md
```

---

# 📊 Dataset

Dataset used:

* IPL Matches Dataset
* Ball-by-ball IPL Deliveries Dataset

Recommended source:

* Kaggle IPL Dataset

Files used:

```text
matches.csv
deliveries.csv
```

---

# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone https://github.com/yourusername/cricket-analytics.git
cd cricket-analytics
```

---

## 2️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
cricket_analysis.ipynb
```

---

# 🚀 Run Streamlit Dashboard

```bash
streamlit run app.py
```

Dashboard will open automatically in browser.

---

# 🌐 Run FastAPI Backend

```bash
uvicorn api:app --reload
```

API Docs:

```text
http://127.0.0.1:8000/docs
```

---

# 🧠 Machine Learning Workflow

The project performs:

* Data cleaning
* Feature engineering
* Match state analysis
* Live score modeling
* Win probability prediction

### Features Used

```text
current_score
overs
wickets_left
run_rate
```

---

# 📈 Model Used

```text
XGBoost Classifier
```

### Evaluation Metrics

* Accuracy Score
* Confusion Matrix
* Classification Report

---

# 👤 Player Impact Analysis

Player impact scores are generated using:

```text
Impact Score =
(Runs × Strike Rate) / 100
```

This helps identify:

* Top performers
* Match-winning players
* High-impact batsmen

---

# 📊 Dashboard Features

### Win Predictor

* Live match win probability

### Player Insights

* Top impact players
* Strike rate analysis

### Venue Analysis

* High scoring stadiums
* Venue trends

---

# 🔥 FastAPI Endpoints

## Home Endpoint

```http
GET /
```

## Prediction Endpoint

```http
POST /predict
```

### Example Request

```json
{
  "current_score": 120,
  "overs": 12.5,
  "wickets_left": 6,
  "run_rate": 9.6
}
```

### Example Response

```json
{
  "batting_team_win_probability": 0.78,
  "bowling_team_win_probability": 0.22
}
```

---

# 🏆 Key Achievements

✅ Built real-time cricket analytics engine
✅ Created ML-powered win prediction model
✅ Engineered live match features
✅ Developed production-style architecture
✅ Integrated frontend + backend + ML pipeline

---

# 💼 Resume Description

Built a real-time cricket analytics engine using XGBoost and FastAPI that predicts live match win probability using ball-by-ball IPL cricket data and deployed an interactive dashboard using Streamlit.

---

# 📸 Screenshots

Add screenshots here:

* Dashboard UI
* Win Prediction
* Player Analysis
* API Swagger Docs

---

# 🌟 Future Improvements

* Live score API integration
* Docker deployment
* AWS cloud hosting
* Authentication system
* Fantasy team prediction
* Advanced player comparison

---

