from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load(r'C:\Users\vaish\Documents\cricket-analytics\models\live_win_model.pkl')

class MatchInput(BaseModel):
    current_score: int
    overs: float
    wickets_left: int
    run_rate: float

@app.get('/')
def home():
    return {'message':'API Running'}

@app.post('/predict')
def predict(data: MatchInput):

    input_df = pd.DataFrame({
        'current_score':[data.current_score],
        'overs':[data.overs],
        'wickets_left':[data.wickets_left],
        'run_rate':[data.run_rate]
    })

    prediction = model.predict_proba(input_df)[0]

    return {
        'batting_team_win_probability': float(prediction[1]),
        'bowling_team_win_probability': float(prediction[0])
    }