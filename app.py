import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

# Load model
model = joblib.load(r'C:\Users\vaish\Documents\cricket-analytics\models\live_win_model.pkl')

st.set_page_config(layout='wide')

st.title('🏏 Elite Cricket Analytics Dashboard')

# Sidebar Inputs
st.sidebar.header('Match Inputs')

score = st.sidebar.slider('Current Score', 0, 300, 120)
overs = st.sidebar.slider('Overs', 0.0, 20.0, 10.0)
wickets = st.sidebar.slider('Wickets Lost', 0, 10, 3)

run_rate = score / overs if overs > 0 else 0
wickets_left = 10 - wickets

input_df = pd.DataFrame({
    'current_score':[score],
    'overs':[overs],
    'wickets_left':[wickets_left],
    'run_rate':[run_rate]
})

prediction = model.predict_proba(input_df)[0]

# Tabs

tab1, tab2 = st.tabs([
    '📊 Win Probability',
    '👤 Player Insights'
])

with tab1:
    st.metric(
        'Batting Team Win %',
        f'{prediction[1]*100:.2f}%'
    )

    st.metric(
        'Bowling Team Win %',
        f'{prediction[0]*100:.2f}%'
    )

with tab2:
    st.write('Add player analytics here')